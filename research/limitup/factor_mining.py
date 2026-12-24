"""涨停股次日因子挖掘（日线版）。

研究对象：2010 年以来 A 股（沪深，不含北交所）每个收盘涨停的股票·日 T。
可执行口径：T 日收盘后才知道因子值，T+1 开盘买入（T+1 开盘即涨停视为买不到，剔除），
卖出按 T+2 开盘 / T+2 收盘 / T+5 收盘三种持有期计算，扣双边成本。

输入（Tushare 原始字段，parquet，可按年分区，路径用 --data 指定根目录）：
  daily/       ts_code, trade_date, open, high, low, close, pre_close, vol, amount
  adj_factor/  ts_code, trade_date, adj_factor
  stk_limit/   ts_code, trade_date, up_limit, down_limit
  daily_basic/ ts_code, trade_date, turnover_rate, turnover_rate_f, volume_ratio, circ_mv
  st/          ts_code, trade_date            （每日 ST 名单，可选）
  stock_basic/ ts_code, list_date, industry    （可选）
  index_daily/ ts_code, trade_date, close      （可选，用 000001.SH / 000852.SH）

输出：--out 目录下
  events.parquet         每个涨停事件的因子与前瞻收益
  factor_quintiles.csv   各因子分五组、按年统计的平均收益
  factor_summary.csv     各因子在训练/验证/测试段的多空差、单调性、年度胜率
  rule_search.csv        训练段搜索的两因子过滤规则及其样本外表现
  report.md              汇总
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import polars as pl

COST = 0.002  # 双边佣金 + 印花税 + 滑点的保守估计
SPLITS = {  # 训练 / 验证 / 测试（样本外）
    "train": ("2010-01-01", "2018-12-31"),
    "valid": ("2019-01-01", "2021-12-31"),
    "test": ("2022-01-01", "2099-12-31"),
}
LABELS = ["ret_o2", "ret_c2", "ret_c5"]
MAIN_LABEL = "ret_c2"


# ---------------------------------------------------------------- 读数

def _scan(root: Path, name: str) -> pl.LazyFrame | None:
    d = root / name
    if d.is_file():
        return pl.scan_parquet(d)
    files = sorted(d.rglob("*.parquet")) if d.is_dir() else []
    if not files:
        f = root / f"{name}.parquet"
        return pl.scan_parquet(f) if f.is_file() else None
    return pl.concat([pl.scan_parquet(f) for f in files], how="diagonal_relaxed")


def _date(col: str = "trade_date") -> pl.Expr:
    c = pl.col(col)
    return (
        pl.when(c.cast(pl.String).str.len_chars() == 8)
        .then(c.cast(pl.String).str.strptime(pl.Date, "%Y%m%d", strict=False))
        .otherwise(c.cast(pl.String).str.slice(0, 10).str.strptime(pl.Date, "%Y-%m-%d", strict=False))
        .alias(col)
    )


def load_panel(root: Path, start: str) -> pl.DataFrame:
    daily = _scan(root, "daily")
    if daily is None:
        raise SystemExit(f"找不到日线：{root}/daily")
    cols = ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "vol", "amount"]
    df = daily.select(cols).with_columns(_date()).filter(~pl.col("ts_code").str.ends_with(".BJ"))

    adj = _scan(root, "adj_factor")
    lim = _scan(root, "stk_limit")
    if adj is None or lim is None:
        raise SystemExit("需要 adj_factor 和 stk_limit")
    df = df.join(adj.select("ts_code", "trade_date", "adj_factor").with_columns(_date()),
                 on=["ts_code", "trade_date"], how="left")
    df = df.join(lim.select("ts_code", "trade_date", "up_limit", "down_limit").with_columns(_date()),
                 on=["ts_code", "trade_date"], how="left")

    basic = _scan(root, "daily_basic")
    if basic is not None:
        bcols = [c for c in ["turnover_rate", "turnover_rate_f", "volume_ratio", "circ_mv"]
                 if c in basic.collect_schema().names()]
        df = df.join(basic.select("ts_code", "trade_date", *bcols).with_columns(_date()),
                     on=["ts_code", "trade_date"], how="left")

    st = _scan(root, "st")
    if st is not None:
        df = df.join(st.select("ts_code", "trade_date").with_columns(_date())
                     .unique().with_columns(pl.lit(True).alias("is_st")),
                     on=["ts_code", "trade_date"], how="left")
    else:
        df = df.with_columns(pl.lit(None, pl.Boolean).alias("is_st"))

    sb = _scan(root, "stock_basic")
    if sb is not None:
        names = sb.collect_schema().names()
        sel = [c for c in ["ts_code", "list_date", "industry"] if c in names]
        df = df.join(sb.select(sel).unique("ts_code").with_columns(_date("list_date")),
                     on="ts_code", how="left")

    # 预热一年用于滚动特征
    warm = (pl.lit(start).str.strptime(pl.Date) - pl.duration(days=400))
    df = df.filter(pl.col("trade_date") >= warm)
    out = df.collect().sort(["ts_code", "trade_date"])
    out = out.with_columns(pl.col("adj_factor").forward_fill().over("ts_code").fill_null(1.0),
                           pl.col("is_st").fill_null(False))
    return out


def load_index(root: Path) -> pl.DataFrame | None:
    idx = _scan(root, "index_daily")
    if idx is None:
        return None
    df = idx.select("ts_code", "trade_date", "close").with_columns(_date()).collect()
    out = None
    for code, tag in [("000001.SH", "sh"), ("000852.SH", "zz1000")]:
        s = df.filter(pl.col("ts_code") == code).sort("trade_date")
        if s.is_empty():
            continue
        s = s.select(
            "trade_date",
            (pl.col("close") / pl.col("close").shift(5) - 1).alias(f"{tag}_ret5"),
            (pl.col("close") / pl.col("close").shift(20) - 1).alias(f"{tag}_ret20"),
            (pl.col("close") / pl.col("close").rolling_mean(20) - 1).alias(f"{tag}_ma20_dev"),
        )
        out = s if out is None else out.join(s, on="trade_date", how="full", coalesce=True)
    return out


# ---------------------------------------------------------------- 特征

def build_features(df: pl.DataFrame) -> pl.DataFrame:
    eps = 1e-9
    g = "ts_code"
    p = df.with_columns(
        (pl.col("close") * pl.col("adj_factor")).alias("ac"),
        (pl.col("open") * pl.col("adj_factor")).alias("ao"),
        (pl.col("high") * pl.col("adj_factor")).alias("ah"),
        (pl.col("low") * pl.col("adj_factor")).alias("al"),
        (pl.col("close") >= pl.col("up_limit") - 0.005).alias("lu_close"),
        (pl.col("high") >= pl.col("up_limit") - 0.005).alias("lu_touch"),
        (pl.col("close") <= pl.col("down_limit") + 0.005).alias("ld_close"),
        pl.int_range(pl.len()).over(g).alias("age_bars"),
    )
    # 连板数
    p = p.with_columns(
        (~pl.col("lu_close")).cum_sum().over(g).alias("_grp"),
    ).with_columns(
        pl.when(pl.col("lu_close")).then(pl.col("lu_close").cum_sum().over([g, "_grp"])).otherwise(0)
        .alias("boards"),
    )
    r1 = pl.col("ac") / pl.col("ac").shift(1).over(g) - 1
    p = p.with_columns(r1.alias("r1"))
    p = p.with_columns(
        # 前瞻收益：T+1 开盘买
        pl.col("open").shift(-1).over(g).alias("o1_raw"),
        pl.col("up_limit").shift(-1).over(g).alias("up1"),
        pl.col("trade_date").shift(-1).over(g).alias("d1"),
        pl.col("ao").shift(-1).over(g).alias("ao1"),
        pl.col("ao").shift(-2).over(g).alias("ao2"),
        pl.col("ac").shift(-2).over(g).alias("ac2"),
        pl.col("ac").shift(-5).over(g).alias("ac5"),
        # T+2 跌停卖不掉：顺延到 T+3 开盘；T+3 开盘仍跌停则按 T+3 收盘
        pl.col("ld_close").shift(-2).over(g).alias("ld2"),
        ((pl.col("open") <= pl.col("down_limit") + 0.005) & (pl.col("high") <= pl.col("down_limit") + 0.005))
        .shift(-2).over(g).alias("ld2_open_locked"),
        (pl.col("open") <= pl.col("down_limit") + 0.005).shift(-3).over(g).alias("ld3_open"),
        pl.col("ao").shift(-3).over(g).alias("ao3"),
        pl.col("ac").shift(-3).over(g).alias("ac3"),
        # 过去形态（均不含 T 之后）
        (pl.col("ac") / pl.col("ac").shift(5).over(g) - 1).alias("ret_5d"),
        (pl.col("ac").shift(1).over(g) / pl.col("ac").shift(21).over(g) - 1).alias("ret_20d_pre"),
        (pl.col("ac").shift(1).over(g) / pl.col("ac").shift(61).over(g) - 1).alias("ret_60d_pre"),
        (pl.col("ac") / pl.col("ah").rolling_max(250).over(g) - 1).alias("dist_250h"),
        (pl.col("ac") / pl.col("ah").rolling_max(60).over(g) - 1).alias("dist_60h"),
        (pl.col("ac") / pl.col("ac").rolling_mean(20).over(g) - 1).alias("ma20_dev"),
        (pl.col("ac") / pl.col("ac").rolling_mean(60).over(g) - 1).alias("ma60_dev"),
        (pl.col("ac").rolling_mean(5).over(g) / pl.col("ac").rolling_mean(20).over(g) - 1).alias("ma5_20"),
        r1.rolling_std(20).over(g).alias("vol_20d"),
        (pl.col("vol") / (pl.col("vol").shift(1).rolling_mean(5).over(g) + eps)).alias("vol_ratio_5"),
        (pl.col("vol") / (pl.col("vol").shift(1).rolling_mean(60).over(g) + eps)).alias("vol_ratio_60"),
        pl.col("lu_close").cast(pl.Int32).shift(1).rolling_sum(20).over(g).alias("lu_cnt_20d"),
        pl.col("lu_close").cast(pl.Int32).shift(1).rolling_sum(120).over(g).alias("lu_cnt_120d"),
        (pl.col("lu_touch") & ~pl.col("lu_close")).cast(pl.Int32).shift(1).rolling_sum(20).over(g)
        .alias("broken_cnt_20d"),
        # 当日 K 线形态
        (pl.col("open") / pl.col("pre_close") - 1).alias("gap_open"),
        ((pl.col("high") - pl.col("low")) / pl.col("pre_close")).alias("range_pct"),
        (pl.col("low") / pl.col("pre_close") - 1).alias("low_ret"),
        ((pl.col("open") >= pl.col("up_limit") - 0.005) & (pl.col("low") >= pl.col("up_limit") - 0.005))
        .alias("one_word"),
        (pl.col("amount") / (pl.col("amount").shift(1).over(g) + eps)).alias("amt_chg"),
        (pl.col("amount") * 1000).log10().alias("log_amount"),
    )
    if "circ_mv" in p.columns:
        p = p.with_columns((pl.col("circ_mv") * 1e4).log10().alias("log_circ_mv"))
    if "list_date" in p.columns:
        p = p.with_columns((pl.col("trade_date") - pl.col("list_date")).dt.total_days().alias("days_listed"))

    # 市场情绪（T 日收盘后已知）
    mkt = p.group_by("trade_date").agg(
        pl.col("lu_close").sum().alias("mkt_lu_cnt"),
        pl.col("ld_close").sum().alias("mkt_ld_cnt"),
        (pl.col("lu_touch") & ~pl.col("lu_close")).sum().alias("_broken"),
        pl.col("lu_touch").sum().alias("_touch"),
        (pl.col("boards") >= 2).sum().alias("mkt_multi_board_cnt"),
        pl.col("boards").max().alias("mkt_max_boards"),
        pl.col("r1").median().alias("mkt_median_ret"),
        # 昨日涨停股今日表现（赚钱效应），按 T 日聚合
    ).with_columns(
        (pl.col("_broken") / (pl.col("_touch") + eps)).alias("mkt_broken_rate"),
    ).drop("_broken", "_touch")
    prev_lu = p.with_columns(pl.col("lu_close").shift(1).over(g).alias("_prev_lu")).filter(pl.col("_prev_lu"))
    mkt = mkt.join(prev_lu.group_by("trade_date").agg(pl.col("r1").mean().alias("mkt_prev_lu_ret")),
                   on="trade_date", how="left").sort("trade_date")
    mkt = mkt.with_columns(
        (pl.col("mkt_lu_cnt") / (pl.col("mkt_lu_cnt").rolling_mean(20) + eps)).alias("mkt_lu_cnt_rel20"),
    )
    p = p.join(mkt, on="trade_date", how="left")
    if "industry" in p.columns:
        ind = p.filter(pl.col("lu_close")).group_by(["trade_date", "industry"]).agg(
            pl.len().alias("ind_lu_cnt"))
        p = p.join(ind, on=["trade_date", "industry"], how="left").with_columns(pl.col("ind_lu_cnt").fill_null(0))
    return p


def add_next_trading_day(p: pl.DataFrame) -> pl.DataFrame:
    cal = p.select(pl.col("trade_date").unique().sort())
    cal = cal.with_columns(pl.col("trade_date").shift(-1).alias("mkt_next_day"))
    return p.join(cal, on="trade_date", how="left")


def build_events(p: pl.DataFrame, start: str, idx: pl.DataFrame | None) -> pl.DataFrame:
    p = add_next_trading_day(p)
    ev = p.filter(
        pl.col("lu_close")
        & (pl.col("trade_date") >= pl.lit(start).str.strptime(pl.Date))
        & (pl.col("age_bars") >= 20)  # 剔除新股上市初期
        & pl.col("o1_raw").is_not_null()
        & (pl.col("d1") == pl.col("mkt_next_day"))  # T+1 必须是全市场下一交易日（排除停牌，长假不受影响）
    )
    ev = ev.with_columns(
        (pl.col("o1_raw") >= pl.col("up1") - 0.005).alias("t1_open_locked"),
        (pl.when(pl.col("ld2_open_locked").fill_null(False)).then(pl.col("ac3")).otherwise(pl.col("ao2"))
         / pl.col("ao1") - 1 - COST).alias("ret_o2"),
        (pl.when(pl.col("ld2").fill_null(False))
         .then(pl.when(pl.col("ld3_open").fill_null(False)).then(pl.col("ac3")).otherwise(pl.col("ao3")))
         .otherwise(pl.col("ac2")) / pl.col("ao1") - 1 - COST).alias("ret_c2"),
        (pl.col("ac5") / pl.col("ao1") - 1 - COST).alias("ret_c5"),
        # T+1 开盘价由 9:25 集合竞价决定，买入前已知，可作因子
        (pl.col("o1_raw") / pl.col("close") - 1).alias("t1_auction_gap"),
        pl.col("trade_date").dt.year().alias("year"),
        pl.col("trade_date").dt.weekday().alias("weekday"),
        pl.col("one_word").cast(pl.Int8),
        pl.col("is_st").cast(pl.Int8),
        pl.when(pl.col("ts_code").str.starts_with("688") | pl.col("ts_code").str.starts_with("30"))
        .then(1).otherwise(0).alias("is_growth_board"),
    )
    if idx is not None:
        ev = ev.join(idx, on="trade_date", how="left")
    return ev


def add_auction(ev: pl.DataFrame, root: Path) -> pl.DataFrame:
    """T+1 精确开盘竞价（Tushare stk_auction，2025-01-16 起）。没有数据时为空，因子自动被跳过。"""
    au = _scan(root, "auction_live")
    if au is None:
        return ev
    names = au.collect_schema().names()
    cols = [c for c in ["vol", "amount", "turnover_rate", "volume_ratio"] if c in names]
    au = au.select("ts_code", "trade_date", *cols).with_columns(_date()).collect()
    au = au.rename({"trade_date": "d1", **{c: f"t1_auc_{c}" for c in cols}})
    ev = ev.join(au, on=["ts_code", "d1"], how="left")
    if "t1_auc_amount" in ev.columns:
        # 竞价额 / T 日成交额（Tushare 日线 amount 单位千元，竞价 amount 单位元）
        ev = ev.with_columns((pl.col("t1_auc_amount") / (pl.col("amount") * 1000)).alias("t1_auc_amt_ratio"))
    return ev


# ---------------------------------------------------------------- 评估

def _split_expr(name: str) -> pl.Expr:
    a, b = SPLITS[name]
    return pl.col("trade_date").is_between(pl.lit(a).str.strptime(pl.Date), pl.lit(b).str.strptime(pl.Date))


def factor_columns(ev: pl.DataFrame) -> list[str]:
    skip = {"ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "vol", "amount",
            "adj_factor", "up_limit", "down_limit", "ac", "ao", "ah", "al", "lu_close", "lu_touch",
            "ld_close", "age_bars", "_grp", "r1", "o1_raw", "up1", "d1", "ao1", "ao2", "ac2", "ac5", "ao3", "ac3", "ld2", "ld2_open_locked", "ld3_open",
            "t1_open_locked", "mkt_next_day", "year", "list_date", "industry", "circ_mv", *LABELS}
    return [c for c, t in ev.schema.items() if c not in skip and t.is_numeric()]


def quintiles(ev: pl.DataFrame, factors: list[str]) -> pl.DataFrame:
    rows = []
    for f in factors:
        sub = ev.filter(pl.col(f).is_not_null() & pl.col(f).is_finite())
        if sub.height < 500 or sub["year"].n_unique() < 2:
            continue
        # 按年内分位分组，避免不同年代因子水平漂移
        sub = sub.with_columns(
            (pl.col(f).rank("ordinal").over("year") * 5 / pl.len().over("year")).ceil().clip(1, 5)
            .cast(pl.Int8).alias("q"))
        agg = sub.group_by(["year", "q"]).agg(
            pl.len().alias("n"), *[pl.col(l).mean().alias(l) for l in LABELS],
            (pl.col(MAIN_LABEL) > 0).mean().alias("win"))
        rows.append(agg.with_columns(pl.lit(f).alias("factor")))
    return pl.concat(rows).sort(["factor", "year", "q"])


def summarize(q: pl.DataFrame, ev: pl.DataFrame) -> pl.DataFrame:
    out = []
    years = {s: [y for y in ev["year"].unique().to_list()
                 if SPLITS[s][0][:4] <= str(y) <= SPLITS[s][1][:4]] for s in SPLITS}
    for f in q["factor"].unique().to_list():
        qf = q.filter(pl.col("factor") == f)
        rec = {"factor": f}
        for s, ys in years.items():
            qs = qf.filter(pl.col("year").is_in(ys))
            if qs.is_empty():
                continue
            yr = qs.pivot(on="q", index="year", values=MAIN_LABEL).sort("year")
            if "5" not in yr.columns or "1" not in yr.columns:
                continue
            spread = (yr["5"] - yr["1"]).to_numpy()
            rec[f"{s}_spread"] = float(np.nanmean(spread))
            rec[f"{s}_t"] = float(np.nanmean(spread) / (np.nanstd(spread, ddof=1) / math.sqrt(len(spread)) + 1e-12)) \
                if len(spread) > 1 else float("nan")
            rec[f"{s}_year_hit"] = float(np.mean(np.sign(spread) == np.sign(np.nanmean(spread))))
            means = qs.group_by("q").agg(pl.col(MAIN_LABEL).mean()).sort("q")[MAIN_LABEL].to_numpy()
            rec[f"{s}_q1"], rec[f"{s}_q5"] = float(means[0]), float(means[-1])
            rec[f"{s}_mono"] = float(np.corrcoef(np.arange(len(means)), means)[0, 1]) if len(means) > 2 else float("nan")
        out.append(rec)
    df = pl.DataFrame(out)
    if "train_spread" in df.columns and "test_spread" in df.columns:
        df = df.with_columns(
            (pl.col("train_spread").sign() == pl.col("valid_spread").sign()).alias("valid_same_sign"),
            (pl.col("train_spread").sign() == pl.col("test_spread").sign()).alias("test_same_sign"),
        ).sort(pl.col("train_t").abs(), descending=True, nulls_last=True)
    return df


def rule_search(ev: pl.DataFrame, summary: pl.DataFrame, top_k: int = 14) -> pl.DataFrame:
    """在训练段：取最稳定的因子，以训练段分位为阈值，枚举单因子/两因子过滤，样本外只评一次。"""
    tr = ev.filter(_split_expr("train"))
    cand = summary.head(top_k)  # 已按训练段 |t| 降序
    conds = []
    for f, sp in zip(cand["factor"], cand["train_spread"]):
        x = tr[f].drop_nulls().drop_nans().to_numpy()
        if x.size < 500:
            continue
        for qq in (0.2, 0.4) if sp < 0 else (0.6, 0.8):
            thr = float(np.quantile(x, qq))
            expr = pl.col(f) <= thr if sp < 0 else pl.col(f) >= thr
            frac = float(np.mean(x <= thr) if sp < 0 else np.mean(x >= thr))
            if not 0.05 <= frac <= 0.6:  # 阈值落在离散值上时会退化成全选
                continue
            conds.append((f"{f}{'<=' if sp < 0 else '>='}{thr:.4g}", expr))
    rows = []
    for k in (1, 2):
        for combo in itertools.combinations(conds, k):
            if k == 2 and combo[0][0].split("<")[0].split(">")[0] == combo[1][0].split("<")[0].split(">")[0]:
                continue
            name = " & ".join(c[0] for c in combo)
            expr = combo[0][1] if k == 1 else combo[0][1] & combo[1][1]
            rec = {"rule": name}
            for s in SPLITS:
                sel = ev.filter(_split_expr(s) & expr)
                r = sel[MAIN_LABEL].drop_nulls()
                rec[f"{s}_n"] = r.len()
                rec[f"{s}_mean"] = r.mean() if r.len() else None
                rec[f"{s}_win"] = (r > 0).mean() if r.len() else None
                yearly = sel.group_by("year").agg(pl.col(MAIN_LABEL).mean())[MAIN_LABEL]
                rec[f"{s}_year_pos"] = (yearly > 0).mean() if yearly.len() else None
            rows.append(rec)
    df = pl.DataFrame(rows)
    if df.is_empty():
        return df
    # 只按训练段 + 验证段排序选择，测试段仅展示
    return df.filter(pl.col("train_n") >= 300).with_columns(
        pl.min_horizontal("train_mean", "valid_mean").alias("select_score")
    ).sort("select_score", descending=True, nulls_last=True)


def _md(df: pl.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, float):
            return "" if v != v else f"{v:.4f}"
        return "" if v is None else str(v)
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.iter_rows()]
    return "\n".join([head, sep, *body])


def write_report(out: Path, ev: pl.DataFrame, summary: pl.DataFrame, rules: pl.DataFrame) -> None:
    base = ev.group_by("year").agg(pl.len().alias("n"), *[pl.col(l).mean() for l in LABELS],
                                   (pl.col(MAIN_LABEL) > 0).mean().alias("win")).sort("year")
    lines = ["# 涨停股次日因子挖掘（日线）", "",
             f"事件数：{ev.height}（T+1 开盘未封板、可买入）；成本 {COST:.2%} 已扣除。",
             f"主标签 {MAIN_LABEL}：T+1 开盘买、T+2 收盘卖。分段：{SPLITS}", "",
             "## 基准：全部涨停股按年", "", _md(base), "",
             "## 因子稳定性（按训练段 |t| 排序，前 30）", "",
             _md(summary.head(30)), "",
             "## 规则（训练+验证选，测试段为样本外）前 30", "",
             _md(rules.head(30))]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", default="2010-01-01")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    panel = build_features(load_panel(a.data, a.start))
    ev_all = add_auction(build_events(panel, a.start, load_index(a.data)), a.data)
    ev_all.write_parquet(a.out / "events.parquet")
    ev = ev_all.filter(~pl.col("t1_open_locked") & pl.col(MAIN_LABEL).is_not_null())
    print(f"涨停事件 {ev_all.height}，可买入 {ev.height}")
    fac = factor_columns(ev)
    q = quintiles(ev, fac)
    q.write_csv(a.out / "factor_quintiles.csv")
    summary = summarize(q, ev)
    summary.write_csv(a.out / "factor_summary.csv")
    rules = rule_search(ev, summary)
    rules.write_csv(a.out / "rule_search.csv")
    write_report(a.out, ev, summary, rules)
    print(f"完成：{a.out / 'report.md'}")


if __name__ == "__main__":
    main()
