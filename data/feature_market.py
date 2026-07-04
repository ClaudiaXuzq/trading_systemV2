from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-8

FEATURE_COLS = [
    "trade_id",
    "in_position",
    "dir",
    "entry_price",
    "age",
    "pnl_dir",
    "mfe",
    "retrace",
]


def add_market_features(
    df: pd.DataFrame, trades_df: pd.DataFrame
) -> pd.DataFrame:
    """统一入口：添加所有持仓上下文市场特征"""
    df = add_trade_context_features(df, trades_df)
    return df


# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------


def add_trade_context_features(
    df: pd.DataFrame, trades_df: pd.DataFrame
) -> pd.DataFrame:
    """在K线DataFrame上逐笔交易写入持仓上下文特征"""
    if "close" not in df.columns:
        raise KeyError("df 缺少 close 列")

    required_trade_cols = [
        "trade_id", "entry_idx", "exit_idx", "entry_price", "dir",
    ]
    missing = [c for c in required_trade_cols if c not in trades_df.columns]
    if missing:
        raise KeyError(f"trades_df 缺少必要列: {missing}")

    df = df.copy()
    n = len(df)

    ctx_cols = ["trade_id", "dir", "entry_price", "age", "pnl_dir", "mfe", "retrace"]
    for col in ctx_cols:
        df[col] = np.nan
    df["in_position"] = 0

    close_arr = df["close"].values.astype(float)
    col_loc = {c: df.columns.get_loc(c) for c in ctx_cols + ["in_position"]}

    for _, trade in trades_df.iterrows():
        tid = trade["trade_id"]
        eidx = int(trade["entry_idx"])
        xidx = int(trade["exit_idx"])
        eprice = float(trade["entry_price"])
        d = int(trade["dir"])

        if d not in (1, -1):
            raise ValueError(f"Trade {tid}: dir 必须为 1 或 -1, 实际值 = {d}")
        if eidx > xidx:
            raise ValueError(f"Trade {tid}: entry_idx ({eidx}) > exit_idx ({xidx})")
        if eidx < 0 or xidx > n:
            raise ValueError(
                f"Trade {tid}: idx 越界 (entry={eidx}, exit={xidx}, df 长度={n})"
            )
        if xidx == eidx:
            continue

        slc = slice(eidx, xidx)
        n_bars = xidx - eidx

        ip_existing = df.iloc[slc, col_loc["in_position"]].values
        if (ip_existing == 1).any():
            tid_existing = df.iloc[slc, col_loc["trade_id"]].values
            conflict = np.unique(tid_existing[~np.isnan(tid_existing)]).astype(int).tolist()
            raise ValueError(
                f"Trade {tid}: 区间 [{eidx}, {xidx}) 与已有交易 {conflict} 重叠"
            )

        pnl = d * (close_arr[slc] - eprice) / eprice
        mfe = np.maximum.accumulate(pnl)

        df.iloc[slc, col_loc["trade_id"]] = tid
        df.iloc[slc, col_loc["in_position"]] = 1
        df.iloc[slc, col_loc["dir"]] = d
        df.iloc[slc, col_loc["entry_price"]] = eprice
        df.iloc[slc, col_loc["age"]] = np.log1p(np.arange(n_bars, dtype=float))
        df.iloc[slc, col_loc["pnl_dir"]] = np.where(pnl >= 0, 1.0, -1.0)
        df.iloc[slc, col_loc["mfe"]] = mfe
        df.iloc[slc, col_loc["retrace"]] = mfe - pnl

    return df
