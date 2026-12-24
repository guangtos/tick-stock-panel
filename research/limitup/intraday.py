"""第三轮：用 5 分钟线研究涨停当天的盘中买点（2020 年起）。

事件：T 日盘中触及涨停（日线 high >= 涨停价）的股票·日，不含北交所、上市不足 20 天的。
是否触板以日线为准；分钟线只用来确定首次触板、开板、回封的大致时间（2023 年起分钟高低价不完整）。

买点（T 日盘中，买入价为不复权价）：
  board      打板：首次触板的那根 5 分钟线，以涨停价买入
  reseal     回封：首次开板之后再次触板，以涨停价买入
  dip3/dip5  炸板低吸：首次触板之后，价格回落到涨停价 × (1-3%/5%) 时挂单成交
成交口径（打板、回封排队买不到的问题，5 分钟线无法判断，所以给两个边界）：
  _opt   乐观：触板即成交
  _cons  保守：只有买入之后又开板、或当天收盘没封住，才算成交（封死的板视为买不到）
卖出（T+1 起，T+1 跌停顺延）：
  o1  T+1 开盘    m1  T+1 10:00（第 6 根 5 分钟线收盘）    c1  T+1 收盘    c2  T+2 收盘
每笔扣 0.2% 成本。

因子只用买入时已知的信息：T-1 日及以前的日线和市场特征、T 日开盘到买入前的分钟特征、
以及当天在此之前已触板/已炸板的股票数（全部触板股都有分钟线，可以算）。

分段：训练 2020–2022，验证 2023，测试 2024 起。

用法：python -I intraday.py --data <Tushare 根目录> --minute research/minute5 --out research/output_intraday
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factor_mining as fm  # noqa: E402
import setups as su  # noqa: E402

COST = fm.COST
EPS = 0.005
START = "2020-01-01"
SPLITS = {
    "train": ("2020-01-01", "2022-12-31"),
    "valid": ("2023-01-01", "2023-12-31"),
    "test": ("2024-01-01", "2099-12-31"),
}
# T-1 日可知的个股日线特征（来自 factor_mining.build_features）
PREV_STOCK = ["boards", "ret_5d", "ret_20d_pre", "ma20_dev", "ma60_dev", "dist_60h", "dist_250h", "vol_20d",
              "vol_ratio_5", "lu_cnt_20d", "lu_cnt_120d", "broken_cnt_20d", "turnover_rate", "turnover_rate_f",
              "log_circ_mv", "log_amount", "range_pct"]
PREV_MKT = ["mkt_lu_cnt", "mkt_ld_cnt", "mkt_multi_board_cnt", "mkt_max_boards", "mkt_median_ret",
            "mkt_broken_rate", "mkt_prev_lu_ret", "mkt_lu_cnt_rel20"]


# ---------------------------------------------------------------- 分钟线

INCLUDE_PARTS = False


def load_minutes(root: Path, keys: pl.DataFrame) -> pl.DataFrame:
    files = [f for f in root.rglob("*.parquet") if INCLUDE_PARTS or "_parts" not in f.parts]
    if not files:
        raise SystemExit(f"找不到分钟线：{root}")
    lf = pl.concat([pl.scan_parquet(f) for f in files], how="diagonal_relaxed")
    lf = lf.with_columns(
        pl.col("time").cast(pl.String).str.slice(0, 19).str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S", strict=False)
        .alias("ts"),
    ).with_columns(pl.col("ts").dt.date().alias("trade_date"))
    m = lf.select("ts_code", "trade_date", "ts", "open", "high", "low", "close", "volume", "amount")
    m = m.join(keys.lazy(), on=["ts_code", "trade_date"], how="semi")
    m = m.unique(["ts_code", "ts"]).sort(["ts_code", "ts"]).collect()
    return m.with_columns(pl.int_range(pl.len()).over(["ts_code", "trade_date"]).alias("bar"))


def intraday_t(m: pl.DataFrame, ev: pl.DataFrame) -> pl.DataFrame:
    """T 日分钟线 → 每个事件的触板/开板/回封/低吸时点与买入前特征。"""
    x = m.join(ev.select("ts_code", "trade_date", "up_limit", "pre_close", "prev_vol_shares"),
               on=["ts_code", "trade_date"], how="inner")
    up = pl.col("up_limit")
    x = x.with_columns((pl.col("high") >= up - EPS).alias("touch"), (pl.col("low") < up - EPS).alias("below"))
    g = ["ts_code", "trade_date"]
    # 2023 年起分钟高价不完整：日线触板但分钟线看不到的，取分钟最高价那根作为触板时点并标记
    first = x.group_by(g).agg(
        pl.col("bar").filter(pl.col("touch")).min().alias("_tb"),
        pl.col("bar").sort_by(pl.col("high"), descending=True).first().alias("_hb"),
    ).with_columns(pl.coalesce("_tb", "_hb").alias("touch_bar"),
                   pl.col("_tb").is_null().cast(pl.Int8).alias("touch_inferred")).drop("_tb", "_hb")
    x = x.join(first, on=g, how="inner")
    # 首次开板：触板那根收盘没封住算当根开板，否则是之后第一根最低价低于涨停价的
    x = x.with_columns(
        ((pl.col("bar") == pl.col("touch_bar")) & ((pl.col("close") < up - EPS) | (pl.col("touch_inferred") == 1))
         | (pl.col("bar") > pl.col("touch_bar")) & pl.col("below")).alias("is_open"))
    op = x.filter("is_open").group_by(g).agg(pl.col("bar").min().alias("open_bar"))
    x = x.join(op, on=g, how="left")
    rs = x.filter(pl.col("touch") & (pl.col("bar") > pl.col("open_bar"))).group_by(g).agg(
        pl.col("bar").min().alias("reseal_bar"))
    x = x.join(rs, on=g, how="left")
    aggs = [
        pl.col("touch_bar").first(), pl.col("touch_inferred").first(),
        pl.col("open_bar").first(), pl.col("reseal_bar").first(),
        # 买入后是否又开板（保守成交口径）：触板那根收盘没封住也算
        pl.col("open_bar").first().is_not_null().alias("opened_after_touch"),
        ((pl.col("below") & (pl.col("bar") > pl.col("reseal_bar")))
         | ((pl.col("bar") == pl.col("reseal_bar")) & (pl.col("close") < up - EPS))).any().alias("opened_after_reseal"),
        # 买入前特征（首次触板之前的 K 线）
        pl.col("volume").filter(pl.col("bar") < pl.col("touch_bar")).sum().alias("_vol_pre"),
        pl.col("amount").filter(pl.col("bar") < pl.col("touch_bar")).sum().alias("amt_pre_touch"),
        pl.col("low").filter(pl.col("bar") <= pl.col("touch_bar")).min().alias("_low_pre"),
        pl.col("open").first().alias("_day_open"),
        pl.col("volume").filter(pl.col("bar") == pl.col("touch_bar")).sum().alias("_vol_touch_bar"),
        pl.col("volume").filter(pl.col("bar") == 0).sum().alias("_vol_first_bar"),
        # 开板后到回封前的最低价（回封买点的特征）
        pl.col("low").filter((pl.col("bar") >= pl.col("open_bar")) & (pl.col("bar") < pl.col("reseal_bar")))
        .min().alias("_low_open_to_reseal"),
    ]
    for xx in (3, 5):
        aggs.append(pl.col("bar").filter((pl.col("bar") > pl.col("touch_bar"))
                                         & (pl.col("low") <= up * (1 - xx / 100))).min().alias(f"dip{xx}_bar"))
    r = x.group_by(g).agg(aggs)
    r = r.join(ev.select("ts_code", "trade_date", "up_limit", "pre_close", "prev_vol_shares"), on=g, how="left")
    return r.with_columns(
        ((pl.col("touch_bar") + 1) * 5).alias("touch_minute"),
        (pl.col("_vol_pre") / (pl.col("prev_vol_shares") + 1)).alias("vol_pre_touch_vs_prev"),
        (pl.col("_vol_touch_bar") / (pl.col("_vol_pre") / pl.col("touch_bar").clip(1, None) + 1)).alias("touch_bar_vol_mult"),
        (pl.col("_vol_first_bar") / (pl.col("prev_vol_shares") + 1)).alias("first_bar_vol_vs_prev"),
        (pl.col("_day_open") / pl.col("pre_close") - 1).alias("open_ret"),
        (pl.col("_low_pre") / pl.col("pre_close") - 1).alias("low_ret_pre_touch"),
        (pl.col("_low_open_to_reseal") / pl.col("up_limit") - 1).alias("reseal_dip_depth"),
        ((pl.col("reseal_bar") - pl.col("open_bar")) * 5).alias("reseal_wait_min"),
        ((pl.col("open_bar") - pl.col("touch_bar")) * 5).alias("first_seal_min"),
    ).drop("up_limit", "pre_close", "prev_vol_shares")


def market_counts(r: pl.DataFrame, bar_col: str, name: str) -> pl.DataFrame:
    """当天在本事件买入那根之前（严格早于）已触板、已开板的股票数。"""
    out = []
    for (d,), grp in r.group_by(["trade_date"]):
        t = np.sort(grp["touch_bar"].drop_nulls().to_numpy())
        o = np.sort(grp["open_bar"].drop_nulls().to_numpy())
        b = grp[bar_col].to_numpy().astype(float)
        bb = np.nan_to_num(b, nan=-1)
        out.append(grp.select("ts_code", "trade_date").with_columns(
            pl.Series(f"{name}_touched_before", np.where(np.isnan(b), np.nan, np.searchsorted(t, bb, "left"))),
            pl.Series(f"{name}_opened_before", np.where(np.isnan(b), np.nan, np.searchsorted(o, bb, "left"))),
        ))
    return pl.concat(out)


def t1_10am(m: pl.DataFrame, ev: pl.DataFrame) -> pl.DataFrame:
    """T+1 的 10:00 收盘价（第 6 根）。"""
    k = ev.select("ts_code", pl.col("d1").alias("trade_date"), "trade_date_T")
    x = m.filter(pl.col("bar") == 5).join(k, on=["ts_code", "trade_date"], how="inner")
    return x.select("ts_code", pl.col("trade_date_T").alias("trade_date"), pl.col("close").alias("m1_px"))


# ---------------------------------------------------------------- 主流程

def build(data: Path, minute: Path) -> pl.DataFrame:
    panel = fm.build_features(fm.load_panel(data, START)).sort(["ts_code", "trade_date"]).with_row_index("_row")
    g = "ts_code"
    prev = [c for c in PREV_STOCK + PREV_MKT if c in panel.columns]
    panel = panel.with_columns(
        [pl.col(c).shift(1).over(g).alias(f"p_{c}") for c in prev]
        + [(pl.col("vol").shift(1).over(g) * 100).alias("prev_vol_shares"),
           pl.col("trade_date").shift(-1).over(g).alias("d1"),
           pl.col("adj_factor").shift(-1).over(g).alias("af1")]
    )
    panel = fm.add_next_trading_day(panel).sort("_row")  # join 不保证行序，forward_arrays 依赖 _row 与行号一致
    ev = panel.filter(pl.col("lu_touch") & (pl.col("trade_date") >= pl.lit(START).str.strptime(pl.Date))
                      & (pl.col("age_bars") >= 20) & pl.col("d1").is_not_null()
                      & (pl.col("d1") == pl.col("mkt_next_day")))
    keys = pl.concat([ev.select("ts_code", "trade_date"), ev.select("ts_code", pl.col("d1").alias("trade_date"))])
    m = load_minutes(minute, keys.unique())
    r = intraday_t(m, ev)
    ev = ev.join(r, on=["ts_code", "trade_date"], how="inner")  # 分钟线缺失或分钟线未见触板的事件剔除
    for bar_col, name in [("touch_bar", "mkt_at_touch"), ("reseal_bar", "mkt_at_reseal")]:
        ev = ev.join(market_counts(ev, bar_col, name), on=["ts_code", "trade_date"], how="left")
    ev = ev.join(t1_10am(m, ev.with_columns(pl.col("trade_date").alias("trade_date_T"))),
                 on=["ts_code", "trade_date"], how="left")

    # 卖出价（复权到 T 日口径）：o1 / m1 / c1 / c2，T+1 跌停顺延
    a = su.forward_arrays(panel)
    row = ev["_row"].to_numpy()
    code = a["code"][row]
    af_t = ev["adj_factor"].to_numpy()
    n = a["ac"].size
    i1 = np.minimum(row + 1, n - 1)
    ok1 = (row + 1 < n) & (a["code"][i1] == code)
    one_word_down1 = a["ld_open"][i1] & (a["ah"][i1] <= a["al"][i1] + 1e-9)
    i2 = np.minimum(row + 2, n - 1)
    ok2 = (row + 2 < n) & (a["code"][i2] == code)
    exits = {
        "o1": np.where(ok1 & ~one_word_down1, a["ao"][i1], np.where(ok2, a["ao"][i2], np.nan)),
        "c1": su._exit_price(a, row + 1, code),
        "c2": su._exit_price(a, row + 2, code),
    }
    m1 = ev["m1_px"].to_numpy() * ev["af1"].to_numpy()
    exits["m1"] = np.where(ok1 & ~one_word_down1, m1, exits["o1"])
    up = ev["up_limit"].to_numpy()
    buys = {
        "board": (up, ev["touch_bar"].is_not_null().to_numpy(), ev["opened_after_touch"].to_numpy()),
        "reseal": (up, ev["reseal_bar"].is_not_null().to_numpy(), ev["opened_after_reseal"].fill_null(False).to_numpy()),
        "dip3": (up * 0.97, ev["dip3_bar"].is_not_null().to_numpy(), None),
        "dip5": (up * 0.95, ev["dip5_bar"].is_not_null().to_numpy(), None),
    }
    not_sealed = ~ev["lu_close"].to_numpy()
    cols = {}
    for bname, (px, has, opened) in buys.items():
        buy_adj = px * af_t
        variants = {"opt": has} if opened is None else {"opt": has, "cons": has & (opened | not_sealed)}
        for vname, filled in variants.items():
            tag = bname if opened is None else f"{bname}_{vname}"
            cols[f"{tag}_fill"] = filled.astype(np.int8)
            for ename, ex in exits.items():
                cols[f"{tag}_{ename}"] = np.where(filled, ex / buy_adj - 1 - COST, np.nan)
    ev = ev.with_columns([pl.Series(k, v) for k, v in cols.items()])
    return ev.with_columns(pl.col("trade_date").dt.year().alias("year"),
                           pl.col("trade_date").dt.weekday().alias("weekday"),
                           pl.col("ts_code").str.starts_with("30").or_(pl.col("ts_code").str.starts_with("688"))
                           .cast(pl.Int8).alias("is_growth_board"),
                           pl.col("is_st").cast(pl.Int8))


INTRA_COMMON = ["touch_minute", "vol_pre_touch_vs_prev", "touch_bar_vol_mult", "first_bar_vol_vs_prev",
                "open_ret", "low_ret_pre_touch", "mkt_at_touch_touched_before", "mkt_at_touch_opened_before",
                "is_growth_board", "is_st", "weekday"]
INTRA_RESEAL = ["reseal_dip_depth", "reseal_wait_min", "first_seal_min",
                "mkt_at_reseal_touched_before", "mkt_at_reseal_opened_before"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--minute", type=Path, required=True,
                    help="分钟线根目录；默认只读 year= 合并文件，加 --include-parts 可直接读 _parts 分片")
    ap.add_argument("--include-parts", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", default="2020-01-01,2022-12-31,2023-12-31",
                    help="训练起点,训练终点,验证终点；之后为测试段。数据不全时可改，如 2023-01-01,2023-12-31,2024-12-31")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    s0, s1, s2 = a.splits.split(",")
    nxt = lambda d: str(np.datetime64(d) + np.timedelta64(1, "D"))
    SPLITS.update({"train": (s0, s1), "valid": (nxt(s1), s2), "test": (nxt(s2), "2099-12-31")})
    fm.SPLITS = SPLITS
    global INCLUDE_PARTS
    INCLUDE_PARTS = a.include_parts
    ev = build(a.data, a.minute)
    ev.drop([c for c in ev.columns if c.startswith("_")]).write_parquet(a.out / "events_intraday.parquet")
    prev = [c for c in ev.columns if c.startswith("p_")]
    print(f"触板事件（有分钟线）：{ev.height}")
    recs = []
    labels = [c for c in ev.columns if c.startswith(("board_", "reseal_", "dip3_", "dip5_"))
              and c.split("_")[-1] in ("o1", "m1", "c1", "c2") and not c.endswith("_bar")]
    for label in labels:
        facs = prev + INTRA_COMMON + (INTRA_RESEAL if label.startswith("reseal") else [])
        if label.startswith("dip"):
            facs = facs + ["first_seal_min"]  # 低吸在开板之后，首次封板时长已知
        print("评估", label)
        recs.append(su.evaluate(ev, label, [f for f in facs if f in ev.columns], a.out))
    fills = {c: ev[c].mean() for c in ev.columns if c.endswith("_fill")}
    res = pl.DataFrame(recs).sort("test_mean", descending=True, nulls_last=True)
    res.write_csv(a.out / "intraday_summary.csv")
    lines = ["# 涨停盘中买点比较（5 分钟线，2020 起）", "",
             f"事件数：{ev.height}；分段 {SPLITS}；成本 {COST:.2%}", "",
             f"成交率（占触板事件）：{ {k: round(v, 4) for k, v in fills.items()} }", "",
             "均值为扣成本后的每笔收益。_opt 乐观（触板即成交），_cons 保守（封死的板视为买不到）。", "",
             fm._md(res)]
    (a.out / "intraday_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
