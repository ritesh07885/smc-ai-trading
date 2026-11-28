import os
import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None


SYMBOL_CONFIG = {
    "NIFTY 50": {"ticker": "^NSEI", "base": 24500.00, "decimals": 2, "vol_scale": 0.0008, "is_forex": False},
    "BANK NIFTY": {"ticker": "^NSEBANK", "base": 52400.00, "decimals": 2, "vol_scale": 0.0009, "is_forex": False},
    "RELIANCE": {"ticker": "RELIANCE.NS", "base": 1320.00, "decimals": 2, "vol_scale": 0.0010, "is_forex": False},
    "UCOBANK": {"ticker": "UCOBANK.NS", "base": 48.50, "decimals": 2, "vol_scale": 0.0012, "is_forex": False},
    "EUR/USD": {"ticker": "EURUSD=X", "base": 1.08500, "decimals": 5, "vol_scale": 0.0008, "is_forex": True},
    "GBP/USD": {"ticker": "GBPUSD=X", "base": 1.27200, "decimals": 5, "vol_scale": 0.0009, "is_forex": True},
    "XAU/USD": {"ticker": "GC=F", "base": 2650.00, "decimals": 2, "vol_scale": 0.0015, "is_forex": True},
}

EXTRA_SUGGESTIONS = [
    "NIFTY 50",
    "BANK NIFTY",
    "RELIANCE",
    "UCOBANK",
    "TCS",
    "INFY",
    "HDFCBANK",
    "ICICIBANK",
    "SBIN",
    "TATAMOTORS",
    "IRCTC",
    "SUZLON",
    "IDEA",
    "RPOWER",
    "TSLA",
    "EUR/USD",
    "GBP/USD",
    "XAU/USD",
]

INTERVAL_MAP = {
    "1m": ("1m", "5d"),
    "5m": ("5m", "5d"),
    "15m": ("15m", "10d"),
    "1h": ("60m", "1mo"),
}

FREQ_MAP = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "1h": "60min",
}


def _load_master_csv() -> list[str]:
    """Optional nse_stocks.csv (with 'symbol' column) if placed in project folder."""
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nse_stocks.csv")
    if not os.path.exists(csv_path):
        return []
    try:
        mdf = pd.read_csv(csv_path)
        col = "symbol" if "symbol" in mdf.columns else mdf.columns[0]
        return [str(x).strip().upper() for x in mdf[col].dropna().tolist() if str(x).strip()]
    except Exception:
        return []


def get_search_suggestions(query: str, limit: int = 6) -> list[str]:
    """Returns matching stock/index/pair suggestions as user types."""
    master = _load_master_csv()
    pool = list(dict.fromkeys(list(SYMBOL_CONFIG.keys()) + EXTRA_SUGGESTIONS + master))
    q = (query or "").strip().upper()

    if not q:
        return pool[:limit]

    starts = [s for s in pool if s.startswith(q)]
    contains = [s for s in pool if q in s and s not in starts]
    matched = starts + contains

    if not matched:
        normalized = q if ("." in q or "/" in q or "^" in q or "=" in q) else f"{q}.NS"
        return [q, normalized][:limit]

    return matched[:limit]


def resolve_custom_symbol(raw_query: str) -> dict:
    """Resolves any searched ticker/stock/forex pair into a market feed config."""
    clean = (raw_query or "").strip().upper() or "NIFTY 50"

    if clean in SYMBOL_CONFIG:
        cfg = dict(SYMBOL_CONFIG[clean])
        cfg["display_name"] = clean
        return cfg

    is_forex = "/" in clean or "=X" in clean or "=F" in clean
    if is_forex:
        ticker = (
            clean.replace("/", "") + "=X"
            if ("/" in clean and "=X" not in clean and "=F" not in clean)
            else clean
        )
        decimals = 5 if ("USD" in clean and "XAU" not in clean and "GC" not in clean) else 2
        base = 1.08500 if decimals == 5 else 2650.00
    else:
        ticker = clean if ("." in clean or "^" in clean) else f"{clean}.NS"
        decimals = 2
        base = 500.00

    return {
        "display_name": clean,
        "ticker": ticker,
        "base": base,
        "decimals": decimals,
        "vol_scale": 0.0010,
        "is_forex": is_forex,
    }


def _simulated_feed(
    symbol: str,
    timeframe: str,
    bars: int = 120,
    seed_offset: int = 0,
    source_label: str = "Simulated Fallback",
) -> pd.DataFrame:
    cfg = resolve_custom_symbol(symbol)
    base = cfg["base"]
    dec = cfg["decimals"]
    scale = cfg["vol_scale"]
    is_forex = cfg["is_forex"]

    rng = np.random.default_rng(42 + seed_offset)
    t = np.linspace(0, 6 * np.pi, bars)
    wave = np.sin(t) * (base * scale * 4.5) + np.cos(t * 0.4) * (base * scale * 3.0)
    noise = rng.normal(0, base * scale * 0.8, bars).cumsum() * 0.25
    closes = base + wave + noise

    opens = np.roll(closes, 1)
    opens[0] = closes[0] - (base * scale * 0.5)

    spread = np.abs(rng.normal(base * scale * 0.7, base * scale * 0.3, bars))
    highs = np.maximum(opens, closes) + spread
    lows = np.minimum(opens, closes) - spread

    volumes = rng.integers(5000, 30000, bars)
    volumes[-4] = int(volumes.mean() * 2.3)
    volumes[-1] = int(volumes.mean() * 1.8)

    if is_forex:
        oi = np.zeros(bars, dtype=int)
    else:
        oi = (150000 + np.cumsum(rng.integers(-2500, 3200, bars))).clip(min=50000)

    timestamps = pd.date_range(
        end=pd.Timestamp.now().floor("min"),
        periods=bars,
        freq=FREQ_MAP.get(timeframe, "5min"),
    )

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": np.round(opens, dec),
            "high": np.round(highs, dec),
            "low": np.round(lows, dec),
            "close": np.round(closes, dec),
            "volume": volumes,
            "oi": oi,
            "decimals": dec,
            "is_forex": is_forex,
            "data_source": source_label,
        }
    )


def get_market_data(
    symbol: str,
    timeframe: str,
    bars: int = 120,
    seed_offset: int = 0,
    use_live: bool = True,
) -> pd.DataFrame:
    """
    Fetches real market candles via yfinance for any searched symbol/ticker;
    falls back cleanly if market is closed, empty, or offline.
    """
    cfg = resolve_custom_symbol(symbol)
    dec = cfg["decimals"]
    is_forex = cfg["is_forex"]

    if not use_live or yf is None:
        return _simulated_feed(
            cfg["display_name"], timeframe, bars=bars, seed_offset=seed_offset, source_label="Simulated Mode"
        )

    interval, period = INTERVAL_MAP.get(timeframe, ("5m", "5d"))

    try:
        raw = yf.download(
            tickers=cfg["ticker"],
            interval=interval,
            period=period,
            progress=False,
            auto_adjust=False,
        )
        if raw is None or raw.empty:
            return _simulated_feed(
                cfg["display_name"], timeframe, bars=bars, seed_offset=seed_offset, source_label="Fallback (No Live Bars)"
            )

        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        raw = raw.rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        ).dropna(subset=["open", "high", "low", "close"])

        if len(raw) < 20:
            return _simulated_feed(
                cfg["display_name"], timeframe, bars=bars, seed_offset=seed_offset, source_label="Fallback (Insufficient Bars)"
            )

        raw = raw.tail(bars).copy()
        idx = raw.index
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)

        n = len(raw)
        vol = (
            raw["volume"].fillna(0).astype(float).to_numpy()
            if "volume" in raw.columns
            else np.zeros(n)
        )
        if is_forex and np.all(vol == 0):
            rng = np.random.default_rng(100 + seed_offset)
            vol = rng.integers(5000, 25000, n).astype(float)

        oi = (
            np.zeros(n, dtype=int)
            if is_forex
            else np.arange(150000, 150000 + n * 500, 500, dtype=int)
        )

        return pd.DataFrame(
            {
                "timestamp": idx,
                "open": np.round(raw["open"].astype(float).to_numpy(), dec),
                "high": np.round(raw["high"].astype(float).to_numpy(), dec),
                "low": np.round(raw["low"].astype(float).to_numpy(), dec),
                "close": np.round(raw["close"].astype(float).to_numpy(), dec),
                "volume": vol.astype(int),
                "oi": oi,
                "decimals": dec,
                "is_forex": is_forex,
                "data_source": f"Live Feed ({cfg['ticker']})",
            }
        ).reset_index(drop=True)

    except Exception:
        return _simulated_feed(
            cfg["display_name"], timeframe, bars=bars, seed_offset=seed_offset, source_label="Fallback (Feed Error)"
        )