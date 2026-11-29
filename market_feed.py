import os
import io
import json
import urllib.request
import urllib.error
import numpy as np
import pandas as pd

try:
    import yfinance as yf
except Exception:
    yf = None


DATA_PROVIDERS = [
    "Groww (NSE)",
    "yfinance (Free / No Key)",
    "Dhan (NSE API)",
    "Kotak Neo (NSE API)",
    "Angel One SmartAPI (NSE API)",
    "Zerodha Kite (NSE API)",
    "Twelve Data / Alpha Vantage",
]

FOREX_WATCHLIST = [
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "AUD/USD",
    "USD/CAD",
    "USD/CHF",
    "NZD/USD",
    "EUR/GBP",
    "EUR/JPY",
    "GBP/JPY",
    "USD/INR",
    "EUR/INR",
    "GBP/INR",
    "JPY/INR",
]

CORE_NSE_WATCHLIST = [
    "NIFTY 50",
    "BANK NIFTY",
    "FINNIFTY",
    "MIDCPNIFTY",
    "SENSEX",
    "RELIANCE",
    "TMCV",
    "TMPV",
    "TCS",
    "HDFCBANK",
    "ICICIBANK",
    "INFY",
    "SBIN",
    "BHARTIARTL",
    "ITC",
    "LT",
    "HINDUNILVR",
    "BAJFINANCE",
    "KOTAKBANK",
    "AXISBANK",
    "MARUTI",
    "SUNPHARMA",
    "TITAN",
    "ULTRACEMCO",
    "NTPC",
    "POWERGRID",
    "ONGC",
    "TATASTEEL",
    "ADANIENT",
    "ADANIPORTS",
    "WIPRO",
    "HCLTECH",
    "TECHM",
    "M&M",
    "BAJAJFINSV",
    "COALINDIA",
    "ASIANPAINT",
    "NESTLEIND",
    "JSWSTEEL",
    "GRASIM",
    "HINDALCO",
    "DRREDDY",
    "CIPLA",
    "APOLLOHOSP",
    "EICHERMOT",
    "DIVISLAB",
    "BPCL",
    "HEROMOTOCO",
    "BRITANNIA",
    "INDUSINDBK",
    "TATACONSUM",
    "SBILIFE",
    "HDFCLIFE",
    "SHRIRAMFIN",
    "TRENT",
    "BEL",
    "HAL",
    "VBL",
    "ZOMATO",
    "JIOFIN",
    "IRCTC",
    "IRFC",
    "RVNL",
    "SUZLON",
    "YESBANK",
    "IDEA",
    "UCOBANK",
    "PNB",
    "BANKBARODA",
    "CANBK",
    "UNIONBANK",
    "IDFCFIRSTB",
    "FEDERALBNK",
    "AUBANK",
    "BANDHANBNK",
    "CHOLAFIN",
    "MUTHOOTFIN",
    "PFC",
    "RECLTD",
    "NHPC",
    "SJVN",
    "TATAPOWER",
    "ADANIPOWER",
    "ADANIGREEN",
    "JSWENERGY",
    "IEX",
    "CDSL",
    "BSE",
    "MCX",
    "ANGELONE",
    "DMART",
    "NAUKRI",
    "PAYTM",
    "POLICYBZR",
    "DELHIVERY",
    "DIXON",
    "POLYCAB",
    "HAVELLS",
    "VOLTAS",
    "BLUESTARCO",
    "CROMPTON",
    "PIDILITIND",
    "BERGEPAINT",
    "DABUR",
    "MARICO",
    "GODREJCP",
    "COLPAL",
    "MCDOWELL-N",
    "UBL",
    "INDHOTEL",
    "JUBLFOOD",
    "DEVYANI",
    "DLF",
    "GODREJPROP",
    "OBEROIRLTY",
    "PRESTIGE",
    "LODHA",
    "PHOENIXLTD",
    "SIEMENS",
    "ABB",
    "CUMMINSIND",
    "BHEL",
    "CGPOWER",
    "SUZLON",
    "INDUSTOWER",
    "GAIL",
    "IOC",
    "HINDPETRO",
    "PETRONET",
    "IGL",
    "MGL",
    "GUJGASLTD",
    "LTIM",
    "PERSISTENT",
    "COFORGE",
    "MPHASIS",
    "KPITTECH",
    "TATAELXSI",
    "LTTS",
    "OFSS",
    "LUPIN",
    "AUROPHARMA",
    "TORNTPHARM",
    "ALKEM",
    "BIOCON",
    "ZYDUSLIFE",
    "GLENMARK",
    "LAURUSLABS",
    "MAXHEALTH",
    "FORTIS",
    "ASHOKLEY",
    "TVSMOTOR",
    "BAJAJ-AUTO",
    "BHARATFORG",
    "MOTHERSON",
    "SONACOMS",
    "MRF",
    "BALKRISIND",
    "APOLLOTYRE",
    "EXIDEIND",
    "AMARAJABAT",
    "VEDL",
    "NATIONALUM",
    "SAIL",
    "NMDC",
    "JINDALSTEL",
    "APLAPOLLO",
    "PIIND",
    "UPL",
    "SRF",
    "DEEPAKNTR",
    "TATACHEM",
    "AARTIIND",
    "NAVINFLUOR",
    "FLUOROCHEM",
    "CHAMBLFERT",
    "COROMANDEL",
    "ACC",
    "AMBUJACEM",
    "SHREECEM",
    "DALBHARAT",
    "JKCEMENT",
    "RAMCOCEM",
    "PAGEIND",
    "ABFRL",
    "MANYAVAR",
    "KALYANKJIL",
    "BATAINDIA",
    "RELAXO",
    "TITAGARH",
    "MAZDOCK",
    "COCHINSHIP",
    "GRSE",
    "BDL",
    "SOLARINDS",
    "ASTRAL",
    "SUPREMEIND",
    "KEI",
]

EXPLICIT_TICKER_MAP = {
    "NIFTY 50": ("^NSEI", 2, False, 25600.0),
    "^NSEI": ("^NSEI", 2, False, 25600.0),
    "BANK NIFTY": ("^NSEBANK", 2, False, 55000.0),
    "^NSEBANK": ("^NSEBANK", 2, False, 55000.0),
    "FINNIFTY": ("NIFTY_FIN_SERVICE.NS", 2, False, 24000.0),
    "MIDCPNIFTY": ("NIFTY_MID_SELECT.NS", 2, False, 12500.0),
    "SENSEX": ("^BSESN", 2, False, 84000.0),
    "TMCV": ("TMCV.NS", 2, False, 425.0),
    "TMCV.NS": ("TMCV.NS", 2, False, 425.0),
    "TMPV": ("TMPV.NS", 2, False, 258.0),
    "TMPV.NS": ("TMPV.NS", 2, False, 258.0),
    "EUR/USD": ("EURUSD=X", 5, True, 1.09),
    "GBP/USD": ("GBPUSD=X", 5, True, 1.27),
    "USD/JPY": ("USDJPY=X", 3, True, 152.0),
    "AUD/USD": ("AUDUSD=X", 5, True, 0.66),
    "USD/CAD": ("USDCAD=X", 5, True, 1.39),
    "USD/CHF": ("USDCHF=X", 5, True, 0.88),
    "NZD/USD": ("NZDUSD=X", 5, True, 0.60),
    "EUR/GBP": ("EURGBP=X", 5, True, 0.84),
    "EUR/JPY": ("EURJPY=X", 3, True, 165.0),
    "GBP/JPY": ("GBPJPY=X", 3, True, 193.0),
    "USD/INR": ("USDINR=X", 4, True, 84.50),
    "EUR/INR": ("EURINR=X", 4, True, 91.50),
    "GBP/INR": ("GBPINR=X", 4, True, 107.00),
    "JPY/INR": ("JPYINR=X", 4, True, 0.56),
}

DHAN_DEFAULT_MAP = {
    "NIFTY 50": ("13", "IDX_I", "INDEX"),
    "^NSEI": ("13", "IDX_I", "INDEX"),
    "BANK NIFTY": ("25", "IDX_I", "INDEX"),
    "^NSEBANK": ("25", "IDX_I", "INDEX"),
    "RELIANCE": ("2885", "NSE_EQ", "EQUITY"),
    "TCS": ("11536", "NSE_EQ", "EQUITY"),
    "INFY": ("1594", "NSE_EQ", "EQUITY"),
    "HDFCBANK": ("1333", "NSE_EQ", "EQUITY"),
    "ICICIBANK": ("4963", "NSE_EQ", "EQUITY"),
    "SBIN": ("3045", "NSE_EQ", "EQUITY"),
    "IRCTC": ("13611", "NSE_EQ", "EQUITY"),
    "UCOBANK": ("11502", "NSE_EQ", "EQUITY"),
}

INTERVAL_MAP = {
    "1m": ("1m", "2d"),
    "5m": ("5m", "5d"),
    "15m": ("15m", "10d"),
    "1h": ("60m", "1mo"),
}

_CACHED_MASTER_LIST: list[str] | None = None


def _sync_nse_1000_csv(csv_path: str = "nse_stocks.csv", target_count: int = 1200) -> list[str]:
    """Fetches official NSE equity symbol list once and caches up to 1,200 NSE symbols locally."""
    if os.path.exists(csv_path):
        try:
            df_local = pd.read_csv(csv_path)
            for col in ("symbol", "SYMBOL", "ticker", "name"):
                if col in df_local.columns:
                    vals = df_local[col].dropna().astype(str).str.strip().str.upper().tolist()
                    if len(vals) >= 200:
                        return vals[:target_count]
        except Exception:
            pass

    nse_url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
    try:
        req = urllib.request.Request(
            nse_url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                "Accept": "text/csv,*/*;q=0.9",
            },
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw_csv = resp.read().decode("utf-8", errors="ignore")
        df_nse = pd.read_csv(io.StringIO(raw_csv))
        df_nse.columns = [c.strip().upper() for c in df_nse.columns]
        if "SYMBOL" in df_nse.columns:
            if "SERIES" in df_nse.columns:
                df_nse = df_nse[df_nse["SERIES"].astype(str).str.strip().isin(["EQ", "BE"])]
            syms = (
                df_nse["SYMBOL"]
                .dropna()
                .astype(str)
                .str.strip()
                .str.upper()
                .drop_duplicates()
                .head(target_count)
                .tolist()
            )
            if len(syms) >= 200:
                try:
                    pd.DataFrame({"symbol": syms}).to_csv(csv_path, index=False)
                except Exception:
                    pass
                return syms
    except Exception:
        pass

    return []


def get_all_symbols() -> list[str]:
    """Returns full master list: Core NSE + Forex pairs + 1,000+ NSE stocks."""
    global _CACHED_MASTER_LIST
    if _CACHED_MASTER_LIST is not None:
        return _CACHED_MASTER_LIST

    nse_1000 = _sync_nse_1000_csv("nse_stocks.csv", target_count=1200)
    combined = CORE_NSE_WATCHLIST + FOREX_WATCHLIST + nse_1000

    seen = set()
    master = []
    for item in combined:
        sym = str(item).strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            master.append(sym)

    _CACHED_MASTER_LIST = master
    return master


def get_search_suggestions(query: str = "", limit: int = 1500) -> list[str]:
    """Instant prefix + substring search across 1,000+ NSE stocks & Forex pairs."""
    pool = get_all_symbols()
    q = (query or "").strip().upper()
    if not q:
        return pool[:limit]

    q_clean = q.replace(".NS", "")
    starts = [s for s in pool if s.startswith(q_clean)]
    contains = [s for s in pool if q_clean in s and s not in starts]
    matched = starts + contains

    if not matched:
        matched = [q_clean.replace(" ", "")]
    return matched[:limit]


def _load_dhan_map() -> dict[str, tuple[str, str, str]]:
    mapping = dict(DHAN_DEFAULT_MAP)
    csv_path = "dhan_security_map.csv"
    if os.path.exists(csv_path):
        try:
            df_m = pd.read_csv(csv_path)
            for _, row in df_m.iterrows():
                sym = str(row.get("symbol", "")).strip().upper()
                sec_id = str(row.get("security_id", "")).strip()
                seg = str(row.get("exchange_segment", "NSE_EQ")).strip()
                inst = str(row.get("instrument", "EQUITY")).strip()
                if sym and sec_id:
                    mapping[sym] = (sec_id, seg, inst)
        except Exception:
            pass
    return mapping


def _resolve_symbol(symbol: str) -> tuple[str, int, bool, float]:
    key = (symbol or "NIFTY 50").strip().upper()
    if key in EXPLICIT_TICKER_MAP:
        return EXPLICIT_TICKER_MAP[key]

    is_forex = "/" in key or key.endswith("=X")
    if is_forex:
        yf_sym = key if key.endswith("=X") else f"{key.replace('/', '')}=X"
        dec = 4 if "INR" in yf_sym else (3 if "JPY" in yf_sym else 5)
        base_px = 84.50 if "INR" in yf_sym else (150.0 if "JPY" in yf_sym else 1.10)
        return yf_sym, dec, True, base_px

    if key.startswith("^"):
        return key, 2, False, 1000.0

    yf_sym = key if key.endswith(".NS") or key.endswith(".BO") else f"{key}.NS"
    return yf_sym, 2, False, 1000.0


def fetch_dhan_candles(
    symbol: str,
    timeframe: str,
    bars: int,
    dec: int,
    access_token: str,
    client_id: str = "",
) -> pd.DataFrame | None:
    token = (access_token or "").strip()
    if not token:
        return None

    clean_key = (symbol or "").strip().upper().replace(".NS", "")
    dhan_map = _load_dhan_map()
    if clean_key not in dhan_map:
        return None

    sec_id, exchange_segment, instrument = dhan_map[clean_key]
    interval_mins = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}.get(timeframe, 5)

    now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    from_dt = (now_ist - pd.Timedelta(days=5)).strftime("%Y-%m-%d %H:%M:%S")
    to_dt = now_ist.strftime("%Y-%m-%d %H:%M:%S")

    payload = {
        "securityId": sec_id,
        "exchangeSegment": exchange_segment,
        "instrument": instrument,
        "interval": interval_mins,
        "fromDate": from_dt,
        "toDate": to_dt,
    }

    headers = {
        "Content-Type": "application/json",
        "access-token": token,
    }
    if (client_id or "").strip():
        headers["client-id"] = client_id.strip()

    try:
        req = urllib.request.Request(
            "https://api.dhan.co/v2/charts/intraday",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        opens = body.get("open") or []
        highs = body.get("high") or []
        lows = body.get("low") or []
        closes = body.get("close") or []
        vols = body.get("volume") or [0] * len(closes)
        oi_vals = body.get("oi") or [0] * len(closes)
        ts_vals = body.get("timestamp") or []

        if len(closes) < 15:
            return None

        df_d = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(ts_vals, unit="s", utc=True).tz_convert("Asia/Kolkata").tz_localize(None)
                if len(ts_vals) == len(closes)
                else pd.date_range(end=now_ist.tz_localize(None), periods=len(closes), freq=f"{interval_mins}min"),
                "open": pd.Series(opens, dtype=float).round(dec),
                "high": pd.Series(highs, dtype=float).round(dec),
                "low": pd.Series(lows, dtype=float).round(dec),
                "close": pd.Series(closes, dtype=float).round(dec),
                "volume": pd.Series(vols, dtype=float),
                "oi": pd.Series(oi_vals, dtype=int),
                "decimals": dec,
                "is_forex": False,
                "data_source": f"Dhan Live API ({clean_key} | ID:{sec_id})",
            }
        ).dropna(subset=["open", "high", "low", "close"])

        if len(df_d) < 15:
            return None
        return df_d.tail(bars).reset_index(drop=True)
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, Exception):
        return None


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


def _fetch_yfinance(
    yf_sym: str,
    timeframe: str,
    bars: int,
    dec: int,
    is_forex: bool,
    source_tag: str,
) -> pd.DataFrame | None:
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
    data_provider: str = "Groww (NSE)",
    provider_config: dict | None = None,
) -> pd.DataFrame:
    yf_sym, dec, is_forex, base_px = _resolve_symbol(symbol)
    cfg = provider_config or {}
    has_key = bool(str(cfg.get("api_key", "")).strip() or str(cfg.get("access_token", "")).strip())

    if data_provider == "Groww (NSE)":
        key_state = "Key Configured" if has_key else "No Key — Using yfinance"
        if use_live:
            yf_df = _fetch_yfinance(
                yf_sym,
                timeframe,
                bars,
                dec,
                is_forex,
                source_tag=f"Groww [{key_state}] -> yfinance ({yf_sym})",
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
            source_label=f"Groww [{key_state}] -> Simulated Fallback",
        )

    if data_provider == "Dhan (NSE API)" and use_live:
        dhan_df = fetch_dhan_candles(
            symbol=symbol,
            timeframe=timeframe,
            bars=bars,
            dec=dec,
            access_token=str(cfg.get("access_token", "")),
            client_id=str(cfg.get("client_id", "")),
        )
        if dhan_df is not None:
            return dhan_df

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
