import pandas as pd


def _compute_htf_bias(htf_df: pd.DataFrame | None, fallback_df: pd.DataFrame) -> tuple[str, str]:
    src = htf_df if (htf_df is not None and len(htf_df) >= 15) else fallback_df
    closes = src["close"].astype(float)
    last_c = float(closes.iloc[-1])
    ema20 = float(closes.rolling(min(20, len(closes))).mean().iloc[-1])
    ema50 = float(closes.rolling(min(50, len(closes))).mean().iloc[-1])
    recent_h = float(src["high"].iloc[-12:].max())
    recent_l = float(src["low"].iloc[-12:].min())

    if last_c > ema20 >= ema50 and last_c >= (recent_l + 0.5 * max(recent_h - recent_l, 1e-9)):
        return "Bullish", f"HTF Bullish (Price > EMA20/50, Range {recent_l:.2f}-{recent_h:.2f})"
    if last_c < ema20 <= ema50 and last_c <= (recent_l + 0.5 * max(recent_h - recent_l, 1e-9)):
        return "Bearish", f"HTF Bearish (Price < EMA20/50, Range {recent_l:.2f}-{recent_h:.2f})"
    return "Neutral / Range", f"HTF Mixed / Range ({recent_l:.2f}-{recent_h:.2f})"


def _ict_killzone_and_session(df: pd.DataFrame, is_forex: bool) -> tuple[str, str, bool]:
    """
    Returns (session_label, ict_killzone_label, is_favorable_session) in IST.
    """
    if "timestamp" not in df.columns or len(df) == 0:
        return "Session N/A", "Killzone N/A", True

    ts = pd.to_datetime(df["timestamp"].iloc[-1])
    hm = int(ts.hour) + int(ts.minute) / 60.0

    if not is_forex:
        # Indian Market (NSE/MCX) active windows & ICT-style time windows
        if 9.25 <= hm <= 11.5:
            kz = "Indian Open / Morning Killzone (09:15-11:30 IST)"
            return "Indian Morning Momentum Window", kz, True
        if 13.5 <= hm <= 15.25:
            kz = "Indian Afternoon / Close Killzone (13:30-15:15 IST)"
            return "Indian Afternoon / Closing Drive", kz, True
        if 18.5 <= hm <= 22.5:
            kz = "Evening / NY-Overlap Killzone (18:30-22:30 IST)"
            return "Evening / MCX Active Window", kz, True
        return "Off-Peak / Low-Liquidity Hours", "Non-Killzone / Consolidation Window", False
    else:
        # Forex / Gold (IST windows mapped to London / NY Killzones)
        if 12.5 <= hm <= 16.0:
            kz = "ICT London Killzone (12:30-16:00 IST)"
            return "London Active Session", kz, True
        if 17.5 <= hm <= 21.5:
            kz = "ICT NY AM Killzone (17:30-21:30 IST)"
            return "New York AM Session", kz, True
        if 22.5 <= hm <= 23.99 or 0.0 <= hm <= 1.0:
            kz = "ICT NY PM / Silver Bullet Late Window"
            return "New York PM Session", kz, True
        if 5.5 <= hm < 12.5:
            kz = "Asian Range Build Window"
            return "Asian Session", kz, True
        return "Late / Rollover Low-Liquidity Window", "Dead Zone / Low Liquidity", False


def _compute_vwap(df: pd.DataFrame, dec: int) -> tuple[float, str]:
    typical = (df["high"].astype(float) + df["low"].astype(float) + df["close"].astype(float)) / 3.0
    vol = df["volume"].astype(float)
    cum_vol = float(vol.sum())
    if cum_vol > 0:
        vwap = float((typical * vol).sum() / cum_vol)
    else:
        vwap = float(typical.tail(20).mean())

    last_c = float(df["close"].iloc[-1])
    if last_c > vwap:
        pos = "Above VWAP (Bullish Institutional Value)"
    elif last_c < vwap:
        pos = "Below VWAP (Bearish Institutional Value)"
    else:
        pos = "At VWAP (Equilibrium Value)"
    return round(vwap, dec), pos


def _compute_ndog_nwog(df: pd.DataFrame, dec: int) -> tuple[float | None, float | None, str]:
    """
    Estimates New Day Opening Gap (NDOG) and New Week Opening Gap (NWOG)
    from available timestamps.
    """
    if "timestamp" not in df.columns or len(df) < 3:
        return None, None, "NDOG/NWOG N/A"

    temp = df.copy()
    temp["ts"] = pd.to_datetime(temp["timestamp"])
    temp["day"] = temp["ts"].dt.date
    temp["week"] = temp["ts"].dt.to_period("W")

    ndog = None
    days = temp["day"].unique()
    if len(days) >= 2:
        prev_day_close = float(temp[temp["day"] == days[-2]]["close"].iloc[-1])
        curr_day_open = float(temp[temp["day"] == days[-1]]["open"].iloc[0])
        if abs(curr_day_open - prev_day_close) > 1e-9:
            ndog = round((prev_day_close + curr_day_open) / 2.0, dec)

    nwog = None
    weeks = temp["week"].unique()
    if len(weeks) >= 2:
        prev_wk_close = float(temp[temp["week"] == weeks[-2]]["close"].iloc[-1])
        curr_wk_open = float(temp[temp["week"] == weeks[-1]]["open"].iloc[0])
        if abs(curr_wk_open - prev_wk_close) > 1e-9:
            nwog = round((prev_wk_close + curr_wk_open) / 2.0, dec)

    parts = []
    if ndog is not None:
        parts.append(f"NDOG Mid {ndog:.{dec}f}")
    if nwog is not None:
        parts.append(f"NWOG Mid {nwog:.{dec}f}")
    summary = " | ".join(parts) if parts else "No Open Gap in Loaded Window"
    return ndog, nwog, summary


def _detect_amd_phase(
    df: pd.DataFrame,
    sweep_dir: str,
    displacement: bool,
    effective_bias: str,
) -> tuple[str, str]:
    """
    Power of Three (AMD): Accumulation -> Manipulation (Judas Swing) -> Distribution.
    """
    n = len(df)
    if n < 12:
        return "Accumulation", "Early range building; wait for sweep & expansion."

    early_high = float(df["high"].iloc[-12:-4].max())
    early_low = float(df["low"].iloc[-12:-4].min())
    early_span = max(early_high - early_low, 1e-9)
    avg_span = max(float((df["high"] - df["low"]).tail(20).mean()), 1e-9)

    is_tight_box = early_span <= 2.4 * avg_span

    if sweep_dir != "none" and not displacement:
        return (
            "Manipulation (Judas Swing)",
            f"Fake/sweep move ({sweep_dir}) detected; watch for displacement & distribution.",
        )

    if displacement and (
        (effective_bias == "Bullish" and sweep_dir in ("bullish", "none"))
        or (effective_bias == "Bearish" and sweep_dir in ("bearish", "none"))
    ):
        return (
            "Distribution (Expansion)",
            f"Expansion active in {effective_bias} direction; target opposing liquidity.",
        )

    if is_tight_box:
        return (
            "Accumulation (Range Build)",
            "Price compressing/accumulating; expect manipulation sweep before real trend.",
        )

    return (
        "Transition / Re-Accumulation",
        "Price shifting between ranges; wait for clean sweep + displacement.",
    )


def analyze_smc(
    df: pd.DataFrame,
    swing_lookback: int = 3,
    htf_df: pd.DataFrame | None = None,
    symbol: str = "",
    timeframe: str = "",
) -> dict:
    data = df.copy().reset_index(drop=True)
    n = len(data)
    dec = int(data["decimals"].iloc[-1]) if "decimals" in data.columns else 5
    is_forex = bool(data["is_forex"].iloc[-1]) if "is_forex" in data.columns else False

    last_open = float(data["open"].iloc[-1])
    last_high = float(data["high"].iloc[-1])
    last_low = float(data["low"].iloc[-1])
    last_close = float(data["close"].iloc[-1])
    prev_close = float(data["close"].iloc[-2]) if n >= 2 else last_close
    prev_open = float(data["open"].iloc[-2]) if n >= 2 else last_open

    # 1. Swing Highs & Swing Lows
    swing_highs, swing_lows = [], []
    for i in range(swing_lookback, n - swing_lookback):
        wh = data["high"].iloc[i - swing_lookback : i + swing_lookback + 1]
        wl = data["low"].iloc[i - swing_lookback : i + swing_lookback + 1]
        if data["high"].iloc[i] == wh.max():
            swing_highs.append((i, float(data["high"].iloc[i])))
        if data["low"].iloc[i] == wl.min():
            swing_lows.append((i, float(data["low"].iloc[i])))

    recent_sh = swing_highs[-1][1] if swing_highs else float(data["high"].iloc[-12:].max())
    prev_sh = swing_highs[-2][1] if len(swing_highs) >= 2 else recent_sh
    recent_sl = swing_lows[-1][1] if swing_lows else float(data["low"].iloc[-12:].min())
    prev_sl = swing_lows[-2][1] if len(swing_lows) >= 2 else recent_sl

    # 2. Dealing Range, Equilibrium (50%), Premium/Discount & OTE (62%-79%)
    range_high = max(recent_sh, prev_sh)
    range_low = min(recent_sl, prev_sl)
    span = max(range_high - range_low, 1e-9)
    equilibrium = range_low + 0.5 * span
    zone_pos = "Discount (<50%)" if last_close < equilibrium else "Premium (>50%)"

    bull_ote_low = round(range_high - 0.79 * span, dec)
    bull_ote_high = round(range_high - 0.62 * span, dec)
    bear_ote_low = round(range_low + 0.62 * span, dec)
    bear_ote_high = round(range_low + 0.79 * span, dec)

    in_bull_ote = bull_ote_low <= last_close <= bull_ote_high
    in_bear_ote = bear_ote_low <= last_close <= bear_ote_high

    # 3. Equal Highs / Equal Lows (Liquidity Pools)
    tol = span * 0.015
    eqh_active = abs(recent_sh - prev_sh) <= tol and recent_sh != prev_sh
    eql_active = abs(recent_sl - prev_sl) <= tol and recent_sl != prev_sl
    pools = []
    if eqh_active:
        pools.append(f"EQH ~{(recent_sh + prev_sh) / 2:.{dec}f}")
    if eql_active:
        pools.append(f"EQL ~{(recent_sl + prev_sl) / 2:.{dec}f}")
    liq_pools_str = " | ".join(pools) if pools else f"SH {recent_sh:.{dec}f} & SL {recent_sl:.{dec}f}"

    # 4. Market Structure (BOS / CHoCH) & LTF Bias
    if last_close > recent_sh and recent_sh >= prev_sh:
        structure, ltf_bias = "Bullish BOS", "Bullish"
    elif last_close > recent_sh and recent_sh < prev_sh:
        structure, ltf_bias = "Bullish CHoCH", "Bullish"
    elif last_close < recent_sl and recent_sl <= prev_sl:
        structure, ltf_bias = "Bearish BOS", "Bearish"
    elif last_close < recent_sl and recent_sl > prev_sl:
        structure, ltf_bias = "Bearish CHoCH", "Bearish"
    else:
        structure = "Internal Range / Consolidation"
        ltf_bias = "Bullish" if last_close >= data["close"].iloc[-15:].mean() else "Bearish"

    # 5. Multi-Timeframe (MTF) Bias, VWAP & NDOG/NWOG
    htf_bias, htf_detail = _compute_htf_bias(htf_df, data)
    vwap_val, vwap_pos = _compute_vwap(data, dec)
    ndog_mid, nwog_mid, gap_summary = _compute_ndog_nwog(data, dec)

    # 6. Liquidity Sweep + Displacement + Candle Rejection
    body = (data["close"] - data["open"]).abs()
    avg_body = float(body.rolling(10).mean().iloc[-1]) if n >= 10 else float(body.mean())
    last_body = abs(last_close - last_open)
    displacement = last_body >= 1.35 * max(avg_body, 1e-9)

    bullish_rejection = (last_close > last_open) or (prev_close < prev_open and last_close > prev_open)
    bearish_rejection = (last_close < last_open) or (prev_close > prev_open and last_close < prev_open)

    if last_high > recent_sh and last_close < recent_sh:
        sweep_status = f"Buy-Side Liquidity Swept above {recent_sh:.{dec}f}"
        sweep_dir = "bearish"
    elif last_low < recent_sl and last_close > recent_sl:
        sweep_status = f"Sell-Side Liquidity Swept below {recent_sl:.{dec}f}"
        sweep_dir = "bullish"
    else:
        sweep_status = f"No Sweep Yet (Watch {recent_sh:.{dec}f} / {recent_sl:.{dec}f})"
        sweep_dir = "none"

    # 7. Fair Value Gaps (FVG + 50% Consequent Encroachment)
    bullish_fvgs, bearish_fvgs = [], []
    for i in range(2, n):
        if data["low"].iloc[i] > data["high"].iloc[i - 2]:
            bot = float(data["high"].iloc[i - 2])
            top = float(data["low"].iloc[i])
            bullish_fvgs.append(
                {"bottom": round(bot, dec), "mid50": round((bot + top) / 2, dec), "top": round(top, dec)}
            )
        if data["high"].iloc[i] < data["low"].iloc[i - 2]:
            bot = float(data["high"].iloc[i])
            top = float(data["low"].iloc[i - 2])
            bearish_fvgs.append(
                {"bottom": round(bot, dec), "mid50": round((bot + top) / 2, dec), "top": round(top, dec)}
            )
    active_bull_fvg = bullish_fvgs[-1] if bullish_fvgs else None
    active_bear_fvg = bearish_fvgs[-1] if bearish_fvgs else None

    # 8. Order Blocks & Breaker Blocks
    bullish_obs, bearish_obs = [], []
    for i in range(1, n - 1):
        if data["close"].iloc[i] < data["open"].iloc[i] and data["close"].iloc[i + 1] > data["open"].iloc[i + 1]:
            if body.iloc[i + 1] > 1.3 * max(avg_body, 1e-9):
                bullish_obs.append(
                    {"low": round(float(data["low"].iloc[i]), dec), "high": round(float(data["high"].iloc[i]), dec)}
                )
        if data["close"].iloc[i] > data["open"].iloc[i] and data["close"].iloc[i + 1] < data["open"].iloc[i + 1]:
            if body.iloc[i + 1] > 1.3 * max(avg_body, 1e-9):
                bearish_obs.append(
                    {"low": round(float(data["low"].iloc[i]), dec), "high": round(float(data["high"].iloc[i]), dec)}
                )
    active_bull_ob = bullish_obs[-1] if bullish_obs else None
    active_bear_ob = bearish_obs[-1] if bearish_obs else None

    bullish_breaker = active_bear_ob if (active_bear_ob and last_close > active_bear_ob["high"]) else None
    bearish_breaker = active_bull_ob if (active_bull_ob and last_close < active_bull_ob["low"]) else None

    bull_ob_str = (
        f"{active_bull_ob['low']:.{dec}f}-{active_bull_ob['high']:.{dec}f}"
        if active_bull_ob
        else "N/A"
    )
    bear_ob_str = (
        f"{active_bear_ob['low']:.{dec}f}-{active_bear_ob['high']:.{dec}f}"
        if active_bear_ob
        else "N/A"
    )

    # 9. Volume, OI / Forex, Session & ICT Killzone
    avg_vol = float(data["volume"].iloc[-20:].mean())
    last_vol = float(data["volume"].iloc[-1])
    vol_ratio = round(last_vol / max(avg_vol, 1), 2)

    if is_forex:
        oi_signal = "Spot Forex: OI N/A — Session Liquidity, Displacement & Tick Volume"
    else:
        oi_change = int(data["oi"].iloc[-1] - data["oi"].iloc[-5]) if n >= 5 else 0
        if last_close > prev_close and oi_change > 0:
            oi_signal = "Long Buildup (Price Up + OI Up)"
        elif last_close < prev_close and oi_change > 0:
            oi_signal = "Short Buildup (Price Down + OI Up)"
        elif last_close > prev_close and oi_change < 0:
            oi_signal = "Short Covering (Price Up + OI Down)"
        else:
            oi_signal = "Long Unwinding (Price Down + OI Down)"

    session_name, ict_killzone, session_ok = _ict_killzone_and_session(data, is_forex)

    # 10. ATR & Confluence Score (0-100)
    tr = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - data["close"].shift(1)).abs(),
            (data["low"] - data["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = float(tr.iloc[-14:].mean())

    effective_bias = htf_bias if htf_bias in ("Bullish", "Bearish") else ltf_bias
    amd_phase, amd_detail = _detect_amd_phase(data, sweep_dir, displacement, effective_bias)

    score = 25
    if htf_bias == ltf_bias and htf_bias in ("Bullish", "Bearish"):
        score += 15
    if "BOS" in structure or "CHoCH" in structure:
        score += 15
    if sweep_dir != "none":
        score += 15
    if displacement:
        score += 10
    if vol_ratio >= 1.2:
        score += 10
    if session_ok:
        score += 5
    if (effective_bias == "Bullish" and (last_close >= vwap_val or "Discount" in zone_pos)) or (
        effective_bias == "Bearish" and (last_close <= vwap_val or "Premium" in zone_pos)
    ):
        score += 5
    confluence_score = min(score, 100)

    # 11. Clear BUY / SELL / WAIT / NO-TRADE Decision & "Age Kya Karna Hai"
    in_bull_zone = (
        (active_bull_ob and active_bull_ob["low"] * 0.998 <= last_close <= active_bull_ob["high"] * 1.002)
        or (active_bull_fvg and active_bull_fvg["bottom"] * 0.998 <= last_close <= active_bull_fvg["top"] * 1.002)
        or in_bull_ote
    )
    in_bear_zone = (
        (active_bear_ob and active_bear_ob["low"] * 0.998 <= last_close <= active_bear_ob["high"] * 1.002)
        or (active_bear_fvg and active_bear_fvg["bottom"] * 0.998 <= last_close <= active_bear_fvg["top"] * 1.002)
        or in_bear_ote
    )

    bullish_trigger = (
        (sweep_dir == "bullish" and bullish_rejection)
        or (effective_bias == "Bullish" and in_bull_zone and bullish_rejection and (displacement or vol_ratio >= 1.2))
        or (structure in ("Bullish BOS", "Bullish CHoCH") and displacement and vol_ratio >= 1.3 and last_close >= vwap_val)
    )
    bearish_trigger = (
        (sweep_dir == "bearish" and bearish_rejection)
        or (effective_bias == "Bearish" and in_bear_zone and bearish_rejection and (displacement or vol_ratio >= 1.2))
        or (structure in ("Bearish BOS", "Bearish CHoCH") and displacement and vol_ratio >= 1.3 and last_close <= vwap_val)
    )

    if bullish_trigger:
        action_call = "BUY SETUP READY (CONFIRM CANDLE CLOSE)"
        signal = "BUY"
        stage = "STAGE 4: HIGH-CONFLUENCE BUY EXECUTION PLAN"
        entry = round(last_close, dec)
        sl_anchor = active_bull_ob["low"] if active_bull_ob else recent_sl
        stop_loss = round(min(sl_anchor, last_low) - 0.5 * atr, dec)
        target_1 = round(recent_sh, dec)
        target_2 = round(max(recent_sh + 1.5 * atr, entry + 2.0 * max(entry - stop_loss, atr * 0.5)), dec)
        liquidity_magnet = f"Buy-Side Liquidity @ {target_1:.{dec}f} -> Extension {target_2:.{dec}f}"
        next_action = (
            f"1. **KAB BUY KAREIN:** MTF Bias `{effective_bias}` ({htf_detail}) + `{structure}` + AMD `{amd_phase}` + `{vwap_pos}` aur `{sweep_status}` mil rahe hain (Confluence `{confluence_score}/100`). Bullish candle close confirm hone par `~{entry:.{dec}f}` ke aas-paas BUY plan karein.\n"
            f"2. **STOP-LOSS & INVALIDATION:** SL `{stop_loss:.{dec}f}` rakhein. Agar price `{stop_loss:.{dec}f}` ke neeche close kare toh buy setup invalid hai.\n"
            f"3. **LIQUIDITY MAGNET & TARGETS:** Next draw `{liquidity_magnet}` | `{gap_summary}`. Target 1 `{target_1:.{dec}f}` (partial book + SL breakeven) | Target 2 `{target_2:.{dec}f}`.\n"
            f"4. **ICT TIME & FILTER:** `{ict_killzone}` | Vol `{vol_ratio}x` | `{oi_signal}`."
        )
    elif bearish_trigger:
        action_call = "SELL SETUP READY (CONFIRM REJECTION CLOSE)"
        signal = "SELL"
        stage = "STAGE 4: HIGH-CONFLUENCE SELL EXECUTION PLAN"
        entry = round(last_close, dec)
        sl_anchor = active_bear_ob["high"] if active_bear_ob else recent_sh
        stop_loss = round(max(sl_anchor, last_high) + 0.5 * atr, dec)
        target_1 = round(recent_sl, dec)
        target_2 = round(min(recent_sl - 1.5 * atr, entry - 2.0 * max(stop_loss - entry, atr * 0.5)), dec)
        liquidity_magnet = f"Sell-Side Liquidity @ {target_1:.{dec}f} -> Extension {target_2:.{dec}f}"
        next_action = (
            f"1. **KAB SELL KAREIN:** MTF Bias `{effective_bias}` ({htf_detail}) + `{structure}` + AMD `{amd_phase}` + `{vwap_pos}` aur `{sweep_status}` mil rahe hain (Confluence `{confluence_score}/100`). Bearish rejection candle close confirm hone par `~{entry:.{dec}f}` ke aas-paas SELL plan karein.\n"
            f"2. **STOP-LOSS & INVALIDATION:** SL `{stop_loss:.{dec}f}` rakhein. Agar price `{stop_loss:.{dec}f}` ke upar close kare toh sell setup invalid hai.\n"
            f"3. **LIQUIDITY MAGNET & TARGETS:** Next draw `{liquidity_magnet}` | `{gap_summary}`. Target 1 `{target_1:.{dec}f}` (partial book + SL breakeven) | Target 2 `{target_2:.{dec}f}`.\n"
            f"4. **ICT TIME & FILTER:** `{ict_killzone}` | Vol `{vol_ratio}x` | `{oi_signal}`."
        )
    elif effective_bias == "Bullish":
        action_call = "WAIT FOR BUY RETEST IN DISCOUNT / OB / OTE"
        signal = "WAIT (BUY)"
        stage = "STAGE 2: WAIT FOR PULLBACK / CONFIRMATION"
        ref_zone = active_bull_ob["high"] if active_bull_ob else bull_ote_high
        entry = round(ref_zone, dec)
        stop_loss = round((active_bull_ob["low"] if active_bull_ob else bull_ote_low) - 0.5 * atr, dec)
        target_1 = round(recent_sh, dec)
        target_2 = round(recent_sh + 1.2 * atr, dec)
        liquidity_magnet = f"Upside Draw -> {target_1:.{dec}f} (VWAP {vwap_val:.{dec}f})"
        next_action = (
            f"1. **ABHI BUY YA SELL MAT KAREIN:** MTF Bias `{effective_bias}` hai (Confluence `{confluence_score}/100`, AMD `{amd_phase}`, `{vwap_pos}`), lekin abhi live trigger poora nahi hua.\n"
            f"2. **KAB BUY KAREIN:** Price ko `{zone_pos}` mein Bullish OB (`{bull_ob_str}`) ya OTE (`{bull_ote_low:.{dec}f}-{bull_ote_high:.{dec}f}`) tak aane dein aur bullish rejection + volume (`>=1.2x`) ke baad entry lein.\n"
            f"3. **KAB SELL NA KAREIN:** Counter-trend sell sirf tab dekhein jab clear Buy-Side sweep + strong bearish displacement + reversal structure bane.\n"
            f"4. **PLAN LEVELS:** Entry `~{entry:.{dec}f}` | SL `{stop_loss:.{dec}f}` | T1 `{target_1:.{dec}f}` | T2 `{target_2:.{dec}f}` (`{ict_killzone}`)."
        )
    elif effective_bias == "Bearish":
        action_call = "WAIT FOR SELL PULLBACK IN PREMIUM / OB / OTE"
        signal = "WAIT (SELL)"
        stage = "STAGE 2: WAIT FOR PULLBACK / CONFIRMATION"
        ref_zone = active_bear_ob["low"] if active_bear_ob else bear_ote_low
        entry = round(ref_zone, dec)
        stop_loss = round((active_bear_ob["high"] if active_bear_ob else bear_ote_high) + 0.5 * atr, dec)
        target_1 = round(recent_sl, dec)
        target_2 = round(recent_sl - 1.2 * atr, dec)
        liquidity_magnet = f"Downside Draw -> {target_1:.{dec}f} (VWAP {vwap_val:.{dec}f})"
        next_action = (
            f"1. **ABHI BUY YA SELL MAT KAREIN:** MTF Bias `{effective_bias}` hai (Confluence `{confluence_score}/100`, AMD `{amd_phase}`, `{vwap_pos}`), lekin abhi live sell trigger poora nahi hua.\n"
            f"2. **KAB SELL KAREIN:** Price ko `{zone_pos}` mein Bearish OB (`{bear_ob_str}`) ya OTE (`{bear_ote_low:.{dec}f}-{bear_ote_high:.{dec}f}`) tak pull back karne dein aur bearish rejection + `{oi_signal}` ke baad short plan karein.\n"
            f"3. **KAB BUY NA KAREIN:** Counter-trend buy sirf tab dekhein jab clear Sell-Side sweep + strong bullish displacement + reversal structure bane.\n"
            f"4. **PLAN LEVELS:** Entry `~{entry:.{dec}f}` | SL `{stop_loss:.{dec}f}` | T1 `{target_1:.{dec}f}` | T2 `{target_2:.{dec}f}` (`{ict_killzone}`)."
        )
    else:
        action_call = "NO TRADE — RANGE / CHOP GUARD ACTIVE"
        signal = "NO TRADE"
        stage = "STAGE 1: OBSERVE & WAIT FOR LIQUIDITY SWEEP"
        entry = round(last_close, dec)
        stop_loss = round(last_close - atr, dec)
        target_1 = round(recent_sh, dec)
        target_2 = round(recent_sl, dec)
        liquidity_magnet = f"Range Magnet: {recent_sh:.{dec}f} (High) / {recent_sl:.{dec}f} (Low)"
        next_action = (
            f"1. **ABHI KOI TRADE MAT LEIN:** Market `{structure}` / `{htf_detail}` mein hai (Confluence `{confluence_score}/100`, AMD `{amd_phase}`). Choppy range mein buy/sell karne se SL hit hone ka risk zyada rehta hai.\n"
            f"2. **KAB BUY KAREIN:** Jab `{recent_sl:.{dec}f}` / EQL ka sweep ho ya clear Bullish BOS/CHoCH + displacement (`>=1.35x`) + volume surge (`>=1.2x`) mile.\n"
            f"3. **KAB SELL KAREIN:** Jab `{recent_sh:.{dec}f}` / EQH ka sweep ho ya clear Bearish BOS/CHoCH + displacement (`>=1.35x`) + volume surge (`>=1.2x`) mile (`{ict_killzone}`)."
        )

    risk_dist = max(abs(entry - stop_loss), 1e-9)
    rr_t1 = round(abs(target_1 - entry) / risk_dist, 2)
    rr_t2 = round(abs(target_2 - entry) / risk_dist, 2)

    win_prob = round(min(75.0, max(35.0, 32.0 + 0.38 * confluence_score)), 1)
    p_win = win_prob / 100.0
    ev_r = round((p_win * rr_t1) - ((1.0 - p_win) * 1.0), 2)
    conviction_tag = "HIGH" if (win_prob >= 62 and ev_r > 0.25) else ("MEDIUM" if win_prob >= 50 else "LOW / CAUTION")

    concepts_used = {
        "MTF Trend Alignment": f"HTF: {htf_bias} ({htf_detail}) | LTF: {ltf_bias}",
        "ICT Killzone & Session": f"{ict_killzone} | {session_name}",
        "ICT Power of 3 (AMD)": f"{amd_phase} — {amd_detail}",
        "NDOG / NWOG Gap Context": gap_summary,
        "VWAP & Value Context": f"VWAP {vwap_val:.{dec}f} — {vwap_pos}",
        "Market Structure & Magnet": f"{structure} | Draw: {liquidity_magnet}",
        "Swing & EQH/EQL Pools": f"SH {recent_sh:.{dec}f} / SL {recent_sl:.{dec}f} | {liq_pools_str}",
        "Premium/Discount & OTE": f"{zone_pos} (Eq {equilibrium:.{dec}f}) | Bull OTE {bull_ote_low:.{dec}f}-{bull_ote_high:.{dec}f} | Bear OTE {bear_ote_low:.{dec}f}-{bear_ote_high:.{dec}f}",
        "Liquidity Sweep & Disp.": f"{sweep_status} | Displacement: {'Yes' if displacement else 'No'}",
        "Order & Breaker Blocks": f"Bull OB {active_bull_ob} | Bear OB {active_bear_ob} | Bull Brk {bullish_breaker} | Bear Brk {bearish_breaker}",
        "Fair Value Gaps (50% Mid)": f"Bull FVG {active_bull_fvg} | Bear FVG {active_bear_fvg}",
        "Session, Vol, OI & ATR": f"Vol {vol_ratio}x | {oi_signal} | ATR {atr:.{dec}f}",
        "Prob., EV & R:R": f"Win-Est {win_prob}% ({conviction_tag}) | EV {ev_r:+.2f}R | R:R T1 1:{rr_t1}",
    }

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "decimals": dec,
        "last_close": round(last_close, dec),
        "vwap": vwap_val,
        "vwap_pos": vwap_pos,
        "ndog_mid": ndog_mid,
        "nwog_mid": nwog_mid,
        "gap_summary": gap_summary,
        "ict_killzone": ict_killzone,
        "amd_phase": amd_phase,
        "amd_detail": amd_detail,
        "htf_bias": htf_bias,
        "htf_detail": htf_detail,
        "ltf_bias": ltf_bias,
        "effective_bias": effective_bias,
        "structure": structure,
        "liquidity_magnet": liquidity_magnet,
        "zone_pos": zone_pos,
        "equilibrium": round(equilibrium, dec),
        "bull_ote": (bull_ote_low, bull_ote_high),
        "bear_ote": (bear_ote_low, bear_ote_high),
        "liq_pools": liq_pools_str,
        "sweep_status": sweep_status,
        "displacement": displacement,
        "recent_sh": round(recent_sh, dec),
        "recent_sl": round(recent_sl, dec),
        "active_bull_ob": active_bull_ob,
        "active_bear_ob": active_bear_ob,
        "bullish_breaker": bullish_breaker,
        "bearish_breaker": bearish_breaker,
        "active_bull_fvg": active_bull_fvg,
        "active_bear_fvg": active_bear_fvg,
        "session_name": session_name,
        "session_ok": session_ok,
        "vol_ratio": vol_ratio,
        "oi_signal": oi_signal,
        "atr": round(atr, dec),
        "confluence_score": confluence_score,
        "win_prob": win_prob,
        "ev_r": ev_r,
        "conviction_tag": conviction_tag,
        "rr_t1": rr_t1,
        "rr_t2": rr_t2,
        "action_call": action_call,
        "concepts_used": concepts_used,
        "stage": stage,
        "signal": signal,
        "entry": entry,
        "stop_loss": stop_loss,
        "target_1": target_1,
        "target_2": target_2,
        "next_action": next_action,
    }
