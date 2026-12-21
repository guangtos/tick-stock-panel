"""涨停股组合回测：排除信号 + 个股综合打分 + 市场环境开关 + 每日限买 N 只。

读取 factor_mining.py 的输出（events.parquet、factor_summary.csv），全部参数只在训练段确定，
网格在训练+验证段选择，测试段（2022 起）只评估一次。

口径：T 日涨停，T+1 开盘买（开盘封板买不到则跳过），T+2 收盘卖（跌停顺延），已扣 0.2% 成本。
每个入场日的一批持有两天，所以每批只用一半资金；批内等权。

用法：python -I portfolio.py --out research/output_daily
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import polars as pl

LABEL = "ret_c2"
SPLITS = {
    "train": ("2010-01-01", "2018-12-31"),
    "valid": ("2019-01-01", "2021-12-31"),
    "test": ("2022-01-01", "2099-12-31"),
}
MARKET_PREFIX = ("mkt_", "sh_", "zz1000_")
SKIP = {"weekday", "year", "is_st"}  # 不进入综合打分
TRADING_DAYS = 245


def in_split(name: str) -> pl.Expr:
    a, b = SPLITS[name]
    return pl.col("trade_date").is_between(pl.lit(a).str.strptime(pl.Date), pl.lit(b).str.strptime(pl.Date))


def pick_factors(summary: pl.DataFrame, min_t: float) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    s = summary.filter(pl.col("train_t").is_not_null() & (pl.col("train_t").abs() >= min_t))
    stock, market = [], []
    for f, sp in zip(s["factor"], s["train_spread"]):
        if f in SKIP or f.startswith("t1_auc_"):  # 竞价量只有 2025 年起，训练段无数据
            continue
        (market if f.startswith(MARKET_PREFIX) else stock).append((f, 1.0 if sp > 0 else -1.0))
    return stock, market


def add_scores(ev: pl.DataFrame, stock: list[tuple[str, float]], market: list[tuple[str, float]]) -> pl.DataFrame:
    # 个股：当天可买涨停股之间的横截面分位，不用未来信息
    parts = []
    for f, sgn in stock:
        r = pl.col(f).rank("average").over("trade_date") / pl.col(f).count().over("trade_date")
        parts.append((r if sgn > 0 else 1 - r).fill_null(0.5).fill_nan(0.5))
    ev = ev.with_columns(pl.mean_horizontal(parts).alias("stock_score") if parts else pl.lit(0.5).alias("stock_score"))
    # 市场：每个市场因子相对过去 250 个交易日的分位（只用当日及以前）
    days = ev.group_by("trade_date").agg([pl.col(f).first() for f, _ in market]).sort("trade_date")
    mparts = []
    for f, sgn in market:
        x = days[f].to_numpy().astype(float)
        pct = np.full(x.size, np.nan)
        for i in range(x.size):
            lo = max(0, i - 250)
            w = x[lo:i + 1]
            w = w[~np.isnan(w)]
            if w.size >= 60 and not np.isnan(x[i]):
                pct[i] = ((w < x[i]).sum() + 0.5 * (w == x[i]).sum()) / w.size  # 中位秩，处理并列
        mparts.append(pct if sgn > 0 else 1 - pct)
    regime = np.nanmean(np.vstack(mparts), axis=0) if mparts else np.full(days.height, 0.5)
    days = days.select("trade_date").with_columns(pl.Series("regime", regime).fill_nan(0.5))
    return ev.join(days, on="trade_date", how="left")


def exclusion_thresholds(ev: pl.DataFrame) -> dict[str, float]:
    tr = ev.filter(in_split("train"))
    return {
        "t1_auction_gap": float(tr["t1_auction_gap"].quantile(0.8)),
        "gap_open": float(tr["gap_open"].quantile(0.8)),
        "ret_5d": float(tr["ret_5d"].quantile(0.8)),
    }


def simulate(sel: pl.DataFrame, all_days: pl.Series) -> dict:
    """sel：已选中的事件（含 trade_date、LABEL）。按入场批次复利，每批半仓。"""
    coh = sel.group_by("trade_date").agg(pl.col(LABEL).mean().alias("r"), pl.len().alias("n")).sort("trade_date")
    ndays = all_days.len()
    if coh.is_empty() or ndays == 0:
        return {"trades": 0}
    r = coh["r"].to_numpy()
    eq = np.cumprod(1 + 0.5 * r)
    peak = np.maximum.accumulate(eq)
    span = (all_days.max() - all_days.min()).days + 1
    years = max(span, 1) / 365.25
    daily = np.zeros(ndays)
    daily[: r.size] = 0.5 * r  # 仅用于夏普的近似：无交易日为 0
    return {
        "trades": int(coh["n"].sum()),
        "active_days": int(coh.height),
        "avg_trade": float(sel[LABEL].mean()),
        "win": float((sel[LABEL] > 0).mean()),
        "ann": float(eq[-1] ** (1 / years) - 1) if years > 0 else float("nan"),
        "mdd": float((eq / peak - 1).min()),
        "sharpe": float(daily.mean() / (daily.std() + 1e-12) * math.sqrt(TRADING_DAYS)),
        "ann_ex_top5": float(np.prod(1 + 0.5 * np.sort(r)[:-5]) ** (1 / years) - 1) if r.size > 5 else float("nan"),
    }


def select(ev: pl.DataFrame, n: int, gate: float | None, excl: dict[str, float] | None) -> pl.DataFrame:
    x = ev
    if excl is not None:
        x = x.filter((pl.col("one_word") == 0)
                     & ~(pl.col("t1_auction_gap") > excl["t1_auction_gap"])
                     & ~(pl.col("gap_open") > excl["gap_open"])
                     & ~(pl.col("ret_5d") > excl["ret_5d"]))
    if gate is not None:
        x = x.filter(pl.col("regime") >= gate)
    return x.filter(pl.col("stock_score").rank("ordinal", descending=True).over("trade_date") <= n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-t", type=float, default=2.0)
    a = ap.parse_args()
    ev_all = pl.read_parquet(a.out / "events.parquet")
    summary = pl.read_csv(a.out / "factor_summary.csv")
    ev = ev_all.filter(~pl.col("t1_open_locked") & pl.col(LABEL).is_not_null())
    stock, market = pick_factors(summary, a.min_t)
    ev = add_scores(ev, stock, market)
    excl = exclusion_thresholds(ev)
    days = {s: ev.filter(in_split(s))["trade_date"].unique() for s in SPLITS}

    grid = []
    for n, gate, use_ex in itertools.product([1, 3, 5, 10, 10_000], [None, 0.4, 0.5, 0.6], [False, True]):
        sel = select(ev, n, gate, excl if use_ex else None)
        rec = {"top_n": n, "gate": gate if gate is not None else 0.0, "exclude": use_ex}
        for s in SPLITS:
            m = simulate(sel.filter(in_split(s)), days[s])
            rec.update({f"{s}_{k}": v for k, v in m.items()})
        grid.append(rec)
    g = pl.DataFrame(grid).with_columns(
        pl.min_horizontal("train_ann", "valid_ann").alias("select_score")
    ).sort("select_score", descending=True, nulls_last=True)
    g.write_csv(a.out / "portfolio_grid.csv")

    best = g.row(0, named=True)
    sel = select(ev, best["top_n"], best["gate"] or None, excl if best["exclude"] else None)
    yearly = []
    for y in sorted(ev["trade_date"].dt.year().unique().to_list()):
        sy = sel.filter(pl.col("trade_date").dt.year() == y)
        dy = ev.filter(pl.col("trade_date").dt.year() == y)["trade_date"].unique()
        yearly.append({"year": y, **simulate(sy, dy)})
    yl = pl.DataFrame(yearly)
    yl.write_csv(a.out / "portfolio_yearly.csv")
    sel.select("trade_date", "ts_code", "stock_score", "regime", LABEL).write_csv(a.out / "portfolio_trades.csv")

    def md(df: pl.DataFrame) -> str:
        f = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
        return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns),
                          *["| " + " | ".join(f(v) for v in r) + " |" for r in df.iter_rows()]])

    cols = ["top_n", "gate", "exclude"] + [f"{s}_{k}" for s in SPLITS for k in ("ann", "mdd", "avg_trade", "trades")]
    lines = [
        "# 涨停股组合回测", "",
        f"个股打分因子（训练段 |t|≥{a.min_t}，方向取训练段）：{stock}", "",
        f"市场环境因子：{market}", "",
        f"排除阈值（训练段 80% 分位，另排除一字板）：{excl}", "",
        "选择规则：train_ann 与 valid_ann 的较小者最大；测试段仅评估。", "",
        "## 网格（前 15）", "", md(g.select([c for c in cols if c in g.columns]).head(15)), "",
        "## 选中配置逐年", "", md(yl), "",
    ]
    (a.out / "portfolio_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12]))
    print(md(yl))


if __name__ == "__main__":
    main()
