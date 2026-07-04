from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-8

DEFAULT_WMA_SHORT_PERIOD = 10
DEFAULT_WMA_LONG_PERIOD = 1500


def _build_wma_column_names(
    wma_short_period: int,
    wma_long_period: int,
) -> dict[str, str]:
    """构造与 WMA 周期绑定的列名。"""
    if wma_short_period <= 0 or wma_long_period <= 0:
        raise ValueError("WMA periods must be positive integers")

    return {
        "short": f"wma{wma_short_period}",
        "long": f"wma{wma_long_period}",
        "short_rel": f"wma{wma_short_period}_rel",
        "long_rel": f"wma{wma_long_period}_rel",
        "short_slope": f"wma{wma_short_period}_slope",
        "long_slope": f"wma{wma_long_period}_slope",
    }


def get_basic_feature_cols(
    wma_short_period: int = DEFAULT_WMA_SHORT_PERIOD,
    wma_long_period: int = DEFAULT_WMA_LONG_PERIOD,
) -> list[str]:
    """返回当前 WMA 窗口下的基础特征列名。"""
    wma_cols = _build_wma_column_names(wma_short_period, wma_long_period)
    return [
        "log_ret",
        "hl_range",
        "oc_ret",
        "shadow_imbalance",
        wma_cols["short_rel"],
        wma_cols["long_rel"],
        "wma_spread",
        wma_cols["short_slope"],
        wma_cols["long_slope"],
        "atr14_rel",
        "vol_z20",
        "taker_buy_ratio",
        "wma_spread_slope",
        "wma_spread_accel",
        "rsi14",
        "adx14",
        "macd_hist",
    ]

FEATURE_COLS = get_basic_feature_cols()


def add_basic_features(
    df: pd.DataFrame,
    wma_short_period: int = DEFAULT_WMA_SHORT_PERIOD,
    wma_long_period: int = DEFAULT_WMA_LONG_PERIOD,
) -> pd.DataFrame:
    """统一入口：添加所有基础特征"""
    required_cols = ["open", "high", "low", "close", "volume"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"df 缺少必要列: {missing_cols}")

    out = df.copy()

    numeric_cols = required_cols + [
        col
        for col in ["taker_buy_base_asset_volume", "taker_buy_volume"]
        if col in out.columns
    ]
    out[numeric_cols] = out[numeric_cols].apply(pd.to_numeric, errors="coerce")

    out = add_returns(out)
    out = add_wma(
        out,
        wma_short_period=wma_short_period,
        wma_long_period=wma_long_period,
    )
    out = add_atr(out)
    out = add_rsi(out)
    out = add_adx(out)
    out = add_macd(out)
    out = add_vol_z(out)
    out = add_shadow_imbalance(out)
    out = add_taker_buy_ratio(out)
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _calc_wma(series: pd.Series, window: int) -> pd.Series:
    """计算线性加权移动均线"""
    if window <= 0:
        raise ValueError("window must be a positive integer")

    weights = np.arange(1, window + 1, dtype=float)
    weight_sum = weights.sum()

    return series.rolling(window=window, min_periods=window).apply(
        lambda values: np.dot(values, weights) / weight_sum,
        raw=True,
    )


# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """计算对数收益率、振幅和K线实体涨跌幅"""
    close = df["close"]
    prev_close = close.shift(1)

    df["log_ret"] = np.log((close + EPS) / (prev_close + EPS))
    df["hl_range"] = (df["high"] - df["low"]) / (close + EPS)
    df["oc_ret"] = close / (df["open"] + EPS) - 1.0
    return df


def add_wma(
    df: pd.DataFrame,
    wma_short_period: int = DEFAULT_WMA_SHORT_PERIOD,
    wma_long_period: int = DEFAULT_WMA_LONG_PERIOD,
) -> pd.DataFrame:
    """计算WMA均线及相对位置、spread和斜率"""
    close = df["close"]

    wma_cols = _build_wma_column_names(wma_short_period, wma_long_period)
    short_col = wma_cols["short"]
    long_col = wma_cols["long"]

    df[short_col] = _calc_wma(close, wma_short_period)
    df[long_col] = _calc_wma(close, wma_long_period)
    df[wma_cols["short_rel"]] = close / (df[short_col] + EPS) - 1.0
    df[wma_cols["long_rel"]] = close / (df[long_col] + EPS) - 1.0
    df["wma_spread"] = df[short_col] / (df[long_col] + EPS) - 1.0
    df[wma_cols["short_slope"]] = df[short_col].pct_change()
    df[wma_cols["long_slope"]] = df[long_col].pct_change()
    df["wma_spread_slope"] = df["wma_spread"].pct_change()
    df["wma_spread_accel"] = df["wma_spread_slope"].diff()
    return df


def add_atr(df: pd.DataFrame) -> pd.DataFrame:
    """计算14周期ATR相对值"""
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr_components = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    )
    tr = tr_components.max(axis=1)
    atr14 = tr.ewm(alpha=1/14, adjust=False).mean()
    df["atr14_rel"] = atr14 / (close + EPS)
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """计算 RSI，使用 Wilder 平滑，归一化至 [0, 1]"""
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / (avg_loss + EPS)
    df["rsi14"] = (100 - 100 / (1 + rs)) / 100
    return df


def add_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """计算 ADX，使用 Wilder 平滑，归一化至 [0, 1]"""
    high = df["high"]
    low = df["low"]
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    up_move = high - prev_high
    down_move = prev_low - low

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    atr = df["atr14_rel"] * df["close"]
    smoothed_plus_dm = plus_dm.ewm(alpha=1 / period, adjust=False).mean()
    smoothed_minus_dm = minus_dm.ewm(alpha=1 / period, adjust=False).mean()

    plus_di = smoothed_plus_dm / (atr + EPS)
    minus_di = smoothed_minus_dm / (atr + EPS)

    dx = (plus_di - minus_di).abs() / (plus_di + minus_di + EPS)
    df["adx14"] = dx.ewm(alpha=1 / period, adjust=False).mean() / 1
    return df


def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    """计算 MACD histogram，用 ATR 归一化"""
    close = df["close"]
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - signal_line
    atr14 = df["atr14_rel"] * close
    df["macd_hist"] = macd_hist / (atr14 + EPS)
    return df


def add_vol_z(df: pd.DataFrame) -> pd.DataFrame:
    """计算20周期成交量z-score"""
    volume = df["volume"]
    vol_mean_20 = volume.rolling(window=20, min_periods=20).mean()
    vol_std_20 = volume.rolling(window=20, min_periods=20).std()
    df["vol_z20"] = (volume - vol_mean_20) / (vol_std_20 + EPS)
    return df


def add_shadow_imbalance(df: pd.DataFrame) -> pd.DataFrame:
    """计算上下影线不对称度"""
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    upper_shadow = high - np.maximum(open_, close)
    lower_shadow = np.minimum(open_, close) - low
    df["shadow_imbalance"] = (upper_shadow - lower_shadow) / (high - low + EPS)
    return df


def add_taker_buy_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """计算主动买入占比"""
    volume = df["volume"]

    if "taker_buy_base_asset_volume" in df.columns:
        taker_buy = df["taker_buy_base_asset_volume"]
    elif "taker_buy_volume" in df.columns:
        taker_buy = df["taker_buy_volume"]
    else:
        taker_buy = pd.Series(np.nan, index=df.index, dtype=float)
    df["taker_buy_ratio"] = taker_buy / (volume + EPS)
    return df
