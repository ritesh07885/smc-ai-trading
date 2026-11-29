import os
import numpy as np
import pandas as pd

try:
    import yfinance as yf
except Exception:
    yf = None


DATA_PROVIDERS = [
    "yfinance (Free / No Key)",
    "Dhan (NSE API)",
    "Kotak Neo (NSE API)",
    "Angel One SmartAPI (NSE API)",
    "Zerodha Kite (NSE API)",
    "Twelve Data / Alpha Vantage",
]

BASE_WATCHLIST = [
    "NIFTY 50",
    "BANK NIFTY",
    "RELIANCE",
    "TMCV",
    "TMPV",
    "TCS",
    "INFY",
    "HDFCBANK",
    "ICICIBANK",
    "SBIN",
    "IRCTC",
    "UCOBANK",
    "EUR/USD",
    "GBP/USD",
]

EXPLICIT_TICKER_MAP = {
    "NIFTY 50": ("^NSEI", 2, False, 25600.0),
    "^NSEI": ("^NSEI", 2, False, 25600.0),
    "BANK NIFTY": ("^NSEBANK", 2, False, 55000.0),
    "^NSEBANK": ("^NSEBANK", 2, False, 55000.0),
    "TMCV": ("TMCV.NS", 2, False, 425.0),
    "TMCV.NS": ("TMCV.NS", 2, False, 425.0),
    "TMPV": ("TMPV.NS", 2, False, 258.0),
    "TMPV.NS": ("TMPV.NS", 2, False, 258.0),
    "EUR/USD": ("EURUSD=X", 5, True, 1.09),
    "GBP/USD": ("GBPUSD=X", 5, True, 1.27),
}

INTERVAL_MAP = {
    "1m": ("1m", "2d"),
    "5m": ("5m", "5d"),
    "15m": ("15m", "10d"),
    "1h": ("60m", "1mo"),
}


def _load_extra_symbols() -> list[str]:
    extras = []
    csv_path = "nse_stocks.csv"
    if os.path.exists(csv_path):
        try:
            df_csv = pd.read_csv(csv_path)
            for col in ("symbol", "ticker", "name"):
                if col in df_csv.columns:
                    vals = df_csv[col].dropna().astype(str).str.strip().tolist()
                    extras.extend(vals)
                    break
        except Exception:
            pass
    merged = []
    for item in BASE_WATCHLIST + extras:
        u = item.strip().upper()
        if u and u not in merged:
            merged.append(u)
    return merged


def get_search_suggestions(query: str = "", limit: int = 6) -> list[str]:
    pool = _load_extra_symbols()
    q = (query or "").strip().upper()
    if not q:
        return pool[:limit]
    starts = [s for s in pool if s.startswith(q)]
    contains = [s for s in pool if q in s and s not in starts]
    matched = starts + contains
    if not matched:
        clean_q = q.replace(".NS", "").replace(" ", "")
        matched = [clean_q]
    return matched[:limit]


def _resolve_symbol(symbol: str) -> tuple[str, int, bool, float]:
    key = (symbol or "NIFTY 50").strip().upper()
    if key in EXPLICIT_TICKER_MAP:
        return EXPLICIT_TICKER_MAP[key]

    is_forex = "/" in key or key.endswith("=X")
    if is_forex:
        yf_sym = key if key.endswith("=X") else f"{key.replace('/', '')}=X"
        return yf_sym, 5, True, 1.10

    if key.startswith("^"):
        return key, 2, False, 1000.0

    yf_sym = key if key.endswith(".NS") or key.endswith(".BO") else f"{key}.NS"
    return yf_sym, 2, False, 1000.0


def _fallback_df(
    symbol: str,
    timeframe: str,
    bars: int,
    seed_offset: int,
    dec: int,
    is_forex: bool,
    base_px: float,
    source_label: str,
) -> pd.DataFrame:
    rng = np.random.default_rng(abs(hash((symbol, timeframe, seed_offset))) % (2**32))
    step_vol = base_px * (0.0008 if is_forex else 0.003)
    closes = [base_px]
    for _ in range(1, bars):
        move = float(rng.normal(0, step_vol))
        closes.append(max(0.05, closes[-1] + move))

    rows = []
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    freq_map = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h"}
    idx = pd.date_range(end=now, periods=bars, freq=freq_map.get(timeframe, "5min"))

    for i in range(bars):
        c = closes[i]
        o = closes[i - 1] if i > 0 else c
        wick = abs(float(rng.normal(0, step_vol * 0.6)))
        h = max(o, c) + wick
        l = max(0.01, min(o, c) - wick)
        vol = int(rng.integers(15000, 120000)) if not is_forex else int(rng.integers(500, 5000))
        oi = int(rng.integers(250000, 1500000)) if not is_forex else 0
        rows.append(
            {
                "timestamp": idx[i],
                "open": round(o, dec),
                "high": round(h, dec),
                "low": round(l, dec),
                "close": round(c, dec),
                "volume": vol,
                "oi": oi,
                "decimals": dec,
                "is_forex": is_forex,
                "data_source": source_label,
            }
        )
    return pd.DataFrame(rows)


def _fetch_yfinance(yf_sym: str, timeframe: str, bars: int, dec: int, is_forex: bool, source_tag: str) -> pd.DataFrame | None:
    if yf is None:
        return None
    interval, period = INTERVAL_MAP.get(timeframe, ("5m", "5d"))
    try:
        raw = yf.download(
            tickers=yf_sym,
            period=period,
            interval=interval,
            progress=False,
            auto_adjust=True,
        )
        if raw is not None and not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw = raw.rename(columns=str.lower).dropna(subset=["open", "high", "low", "close"])
            if len(raw) >= 15:
                sub = raw.tail(bars).copy()
                ts_index = pd.to_datetime(sub.index)
                if getattr(ts_index, "tz", None) is not None:
                    ts_index = ts_index.tz_convert("Asia/Kolkata").tz_localize(None)
                return pd.DataFrame(
                    {
                        "timestamp": ts_index,
                        "open": sub["open"].astype(float).round(dec).values,
                        "high": sub["high"].astype(float).round(dec).values,
                        "low": sub["low"].astype(float).round(dec).values,
                        "close": sub["close"].astype(float).round(dec).values,
                        "volume": sub["volume"].fillna(0).astype(float).values if "volume" in sub.columns else np.zeros(len(sub)),
                        "oi": np.zeros(len(sub), dtype=int),
                        "decimals": dec,
                        "is_forex": is_forex,
                        "data_source": source_tag,
                    }
                ).reset_index(drop=True)
    except Exception:
        pass
    return None


def get_market_data(
    symbol: str,
    timeframe: str = "5m",
    bars: int = 120,
    seed_offset: int = 0,
    use_live: bool = True,
    data_provider: str = "yfinance (Free / No Key)",
    provider_config: dict | None = None,
) -> pd.DataFrame:
    yf_sym, dec, is_forex, base_px = _resolve_symbol(symbol)
    cfg = provider_config or {}
    has_key = bool(str(cfg.get("api_key", "")).strip() or str(cfg.get("access_token", "")).strip())

    # Future-ready hook: if a broker/API key is provided, tag it clearly and try yfinance/fallback safely
    # until direct broker REST/WebSocket candle fetcher is wired in.
    if data_provider != "yfinance (Free / No Key)":
        key_state = "Key Configured" if has_key else "No Key Entered"
        if use_live:
            yf_df = _fetch_yfinance(
                yf_sym,
                timeframe,
                bars,
                dec,
                is_forex,
                source_tag=f"{data_provider} [{key_state}] -> via yfinance ({yf_sym})",
            )
            if yf_df is not None:
                return yf_df
        return _fallback_df(
            symbol,
            timeframe,
            bars,
            seed_offset,
            dec,
            is_forex,
            base_px,
            source_label=f"{data_provider} [{key_state}] -> Simulated Fallback",
        )

    if use_live:
        yf_df = _fetch_yfinance(
            yf_sym,
            timeframe,
            bars,
            dec,
            is_forex,
            source_tag=f"yfinance ({yf_sym})",
        )
        if yf_df is not None:
            return yf_df

    return _fallback_df(
        symbol,
        timeframe,
        bars,
        seed_offset,
        dec,
        is_forex,
        base_px,
        source_label=f"Simulated Fallback ({symbol} — Live Feed Unavailable)",
    )
