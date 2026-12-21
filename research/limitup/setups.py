"""第二轮：同一批涨停事件，比较不同的日线买卖口径。

口径（全部只用决策时点已知的信息，成交价用日线可实现的价格）：
  open1_hH   T+1 开盘买（开盘封板跳过），持有 H 天后收盘卖              H = 2, 5, 10, 20
  close1_hH  T+1 收盘买（T+1 收盘涨停或跌停都跳过），持有 H 天后收盘卖   H = 1, 2, 5, 10
             可额外使用 T+1 当天的特征（t1_ret、t1_range、t1_vol_ratio、t1_touch_lu）
  dipX_hH    T 日收盘后挂 T 收盘价 × (1-X) 的买单，T+1..T+5 内首次最低价触及即成交
             （开盘就低于挂单价则按开盘价成交），成交后持有 H 天收盘卖     X = 3%, 5%, 8%；H = 2, 5, 10
卖出日收盘跌停时顺延到下一日开盘（下一日开盘仍跌停按收盘）。每笔扣 0.2% 成本。

用法：python -I setups.py --data <Tushare 数据根目录> --out research/output_setups
依赖同目录 factor_mining.py。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factor_mining as fm  # noqa: E402

COST = fm.COST
EPS = 0.005


def forward_arrays(panel: pl.DataFrame) -> dict[str, np.ndarray]:
    p = panel
    arr = {c: p[c].to_numpy() for c in ["ao", "ac", "al", "ah"]}
    arr["code"] = p["ts_code"].to_physical().to_numpy() if p["ts_code"].dtype == pl.Categorical \
        else p["ts_code"].cast(pl.Categorical).to_physical().to_numpy()
    arr["ld_close"] = p["ld_close"].fill_null(False).to_numpy()
    arr["lu_close"] = p["lu_close"].fill_null(False).to_numpy()
    arr["ld_open"] = (p["open"] <= p["down_limit"] + EPS).fill_null(False).to_numpy()
    return arr


def _exit_price(a: dict, j: np.ndarray, base_code: np.ndarray) -> np.ndarray:
    """卖出日 j 收盘价；跌停则顺延到 j+1 开盘（仍跌停用 j+1 收盘）。越界或换股返回 nan。"""
    n = a["ac"].size
    out = np.full(j.size, np.nan)
    ok = (j < n)
    jj = np.where(ok, j, 0)
    ok &= a["code"][jj] == base_code
    out[ok] = a["ac"][jj[ok]]
    roll = ok & a["ld_close"][jj]
    j2 = np.minimum(jj + 1, n - 1)
    ok2 = roll & (jj + 1 < n) & (a["code"][j2] == base_code)
    px2 = np.where(a["ld_open"][j2], a["ac"][j2], a["ao"][j2])
    out[roll] = np.nan
    out[ok2] = px2[ok2]
    return out


def build_labels(panel: pl.DataFrame, ev: pl.DataFrame) -> pl.DataFrame:
    a = forward_arrays(panel)
    n = a["ac"].size
    row = ev["_row"].to_numpy()
    code = a["code"][row]
    t_close = a["ac"][row]

    def same(k: np.ndarray | int) -> tuple[np.ndarray, np.ndarray]:
        idx = row + k
        ok = idx < n
        idx = np.where(ok, idx, 0)
        return idx, ok & (a["code"][idx] == code)

    labels: dict[str, np.ndarray] = {}
    # T+1 开盘买
    i1, ok1 = same(1)
    buy = np.where(ok1, a["ao"][i1], np.nan)
    for h in (2, 5, 10, 20):
        labels[f"open1_h{h}"] = _exit_price(a, row + h, code) / buy - 1 - COST  # 持有至 T+h 收盘
    # T+1 收盘买（T+1 收盘涨停/跌停跳过）
    can = ok1 & ~a["lu_close"][i1] & ~a["ld_close"][i1]
    buy_c = np.where(can, a["ac"][i1], np.nan)
    for h in (1, 2, 5, 10):
        labels[f"close1_h{h}"] = _exit_price(a, row + 1 + h, code) / buy_c - 1 - COST
    # 回调挂单
    for x in (0.03, 0.05, 0.08):
        lim = t_close * (1 - x)
        fill_px = np.full(row.size, np.nan)
        fill_k = np.zeros(row.size, dtype=np.int64)
        for d in range(1, 6):
            idx, ok = same(d)
            hit = ok & np.isnan(fill_px) & (a["al"][idx] <= lim)
            fill_px[hit] = np.minimum(a["ao"][idx][hit], lim[hit])
            fill_k[hit] = d
        labels[f"dip{int(x * 100)}_fill"] = (~np.isnan(fill_px)).astype(np.int8)
        for h in (2, 5, 10):
            j = row + fill_k + h
            r = _exit_price(a, j, code) / fill_px - 1 - COST
            labels[f"dip{int(x * 100)}_h{h}"] = np.where(fill_k > 0, r, np.nan)
    # T+1 当日特征（只给 close1 口径用）
    t1 = {
        "t1_ret": np.where(ok1, a["ac"][i1] / t_close - 1, np.nan),
        "t1_range": np.where(ok1, (a["ah"][i1] - a["al"][i1]) / t_close, np.nan),
        "t1_close_pos": np.where(ok1, (a["ac"][i1] - a["al"][i1]) / (a["ah"][i1] - a["al"][i1] + 1e-9), np.nan),
        "t1_touch_lu": np.where(ok1, (a["ah"][i1] >= t_close * 1.095).astype(float), np.nan),
    }
    vol = panel["vol"].to_numpy()
    t1["t1_vol_ratio"] = np.where(ok1, vol[i1] / (vol[row] + 1e-9), np.nan)
    return ev.with_columns([pl.Series(k, v) for k, v in {**labels, **t1}.items()])


def evaluate(ev: pl.DataFrame, label: str, factors: list[str], out: Path) -> dict:
    fm.MAIN_LABEL = label
    fm.LABELS = [label]
    sub = ev.filter(pl.col(label).is_not_null() & pl.col(label).is_finite())
    if sub.height < 1000:
        return {"setup": label, "n": sub.height}
    q = fm.quintiles(sub, factors)
    summ = fm.summarize(q, sub)
    d = out / label
    d.mkdir(parents=True, exist_ok=True)
    q.write_csv(d / "factor_quintiles.csv")
    summ.write_csv(d / "factor_summary.csv")
    rules = fm.rule_search(sub, summ)
    rules.write_csv(d / "rule_search.csv")
    rec = {"setup": label, "n": sub.height}
    for s in fm.SPLITS:
        x = sub.filter(fm._split_expr(s))
        rec[f"{s}_mean"] = x[label].mean()
        rec[f"{s}_median"] = x[label].median()
        yearly = x.group_by("year").agg(pl.col(label).mean())[label]
        rec[f"{s}_year_pos"] = (yearly > 0).mean() if yearly.len() else None
    stable = summ.filter((pl.col("train_t").abs() >= 2) & pl.col("valid_same_sign") & pl.col("test_same_sign")) \
        if "valid_same_sign" in summ.columns else summ.head(0)
    rec["stable_factors"] = stable.height
    if rules.height:
        top = rules.head(1).row(0, named=True)
        rec.update({"best_rule": top["rule"], "rule_train": top["train_mean"], "rule_valid": top["valid_mean"],
                    "rule_test": top["test_mean"], "rule_test_n": top["test_n"],
                    "rule_test_year_pos": top["test_year_pos"]})
        # 训练+验证都为正的规则里，测试段仍为正的比例：衡量规则搜索是否只是过拟合
        good = rules.filter((pl.col("train_mean") > 0) & (pl.col("valid_mean") > 0))
        rec["rules_tv_pos"] = good.height
        rec["rules_tv_pos_test_pos_share"] = (good["test_mean"] > 0).mean() if good.height else None
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", default="2010-01-01")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    panel = fm.build_features(fm.load_panel(a.data, a.start)).sort(["ts_code", "trade_date"]).with_row_index("_row")
    ev = fm.add_auction(fm.build_events(panel, a.start, fm.load_index(a.data)), a.data)
    ev = build_labels(panel, ev)
    ev.drop([c for c in ev.columns if c.startswith("_")]).write_parquet(a.out / "events_setups.parquet")

    base = [f for f in fm.factor_columns(ev) if not f.startswith(("open1_", "close1_", "dip", "_"))]
    t1_feats = ["t1_ret", "t1_range", "t1_close_pos", "t1_touch_lu", "t1_vol_ratio"]
    base_no_t1 = [f for f in base if f not in t1_feats]
    recs = []
    for label in [c for c in ev.columns if c.startswith(("open1_h", "close1_h", "dip")) and not c.endswith("_fill")]:
        if label.startswith("open1_"):
            sub, facs = ev.filter(~pl.col("t1_open_locked")), base_no_t1
        elif label.startswith("close1_"):
            sub, facs = ev, base  # 收盘买：T+1 当日特征已知，竞价也已知
        else:
            sub, facs = ev, [f for f in base_no_t1 if not f.startswith("t1_")]  # 挂单在 T 日收盘后，次日信息未知
        print("评估", label)
        recs.append(evaluate(sub, label, facs, a.out))
    fills = {c: ev[c].mean() for c in ev.columns if c.endswith("_fill")}
    res = pl.DataFrame(recs).sort("test_mean", descending=True, nulls_last=True)
    res.write_csv(a.out / "setups_summary.csv")
    lines = ["# 涨停股多口径比较", "", f"回调挂单成交率：{fills}", "",
             "均值为扣 0.2% 成本后的每笔收益；stable_factors = 训练段|t|≥2 且验证、测试同号的因子数；",
             "rules_tv_pos_test_pos_share = 训练和验证都为正的规则中、测试段仍为正的比例。", "",
             fm._md(res)]
    (a.out / "setups_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
