import streamlit as st
import plotly.graph_objects as go

from market_feed import (
    DATA_PROVIDERS,
    get_market_data,
    get_search_suggestions,
)
from smc_engine import analyze_smc
from ai_chat import ask_smc_ai, get_code_rules_summary

st.set_page_config(page_title="Pro SMC + ICT + AI Trading Engine", layout="wide")

st.markdown(
    """
    <style>
        .block-container {
            max-width: 100% !important;
            padding-top: 2.2rem !important;
            padding-bottom: 2.0rem !important;
            padding-left: 1.6rem !important;
            padding-right: 1.6rem !important;
        }
        [data-testid="stPlotlyChart"],
        [data-testid="stPlotlyChart"] > div,
        [data-testid="stPlotlyChart"] iframe {
            width: 100% !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.35rem !important;
        }
        .stColumn {
            min-width: 0 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

HTF_MAP = {
    "1m": "15m",
    "5m": "1h",
    "15m": "1h",
    "1h": "1h",
}

if "is_running" not in st.session_state:
    st.session_state.is_running = False
if "tick" not in st.session_state:
    st.session_state.tick = 0
if "selected_symbol" not in st.session_state:
    st.session_state.selected_symbol = "NIFTY 50"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "active_bundle" not in st.session_state:
    init_df = get_market_data("NIFTY 50", "5m", bars=120, seed_offset=0, use_live=True)
    init_htf = get_market_data("NIFTY 50", "1h", bars=80, seed_offset=0, use_live=True)
    st.session_state.active_bundle = (
        init_df,
        analyze_smc(init_df, swing_lookback=3, htf_df=init_htf, symbol="NIFTY 50", timeframe="5m"),
    )

with st.sidebar:
    st.header("Stock / Pair Search")
    search_q = st.text_input(
        "Stock ya Pair Search Karein",
        value="",
        placeholder="Jaise: RELIANCE, TMCV, TMPV, TCS...",
    )
    suggestions = get_search_suggestions(search_q, limit=6)

    if search_q.strip():
        symbol = st.selectbox("Matching Suggestions:", suggestions, index=0)
        st.session_state.selected_symbol = symbol
    else:
        default_idx = (
            suggestions.index(st.session_state.selected_symbol)
            if st.session_state.selected_symbol in suggestions
            else 0
        )
        symbol = st.selectbox("Suggestions / Watchlist:", suggestions, index=default_idx)
        st.session_state.selected_symbol = symbol

    st.caption("Quick Suggestions:")
    chip_cols = st.columns(3)
    for idx, s_item in enumerate(suggestions[:6]):
        with chip_cols[idx % 3]:
            if st.button(s_item, key=f"sugg_btn_{s_item}", use_container_width=True):
                st.session_state.selected_symbol = s_item
                st.rerun()

    st.divider()
    st.header("NSE / Market Data API Keys")
    data_provider = st.selectbox("Data Platform / API Source", DATA_PROVIDERS, index=0)

    provider_config = {"provider": data_provider, "api_key": "", "access_token": "", "client_id": ""}
    if data_provider == "Groww (NSE)":
        provider_config["api_key"] = st.text_input("Groww API Key / Token (Optional)", type="password")
        st.caption("Groww key na ho toh bhi yfinance ke zariye NSE data load hota rahega.")
    elif data_provider == "Dhan (NSE API)":
        provider_config["client_id"] = st.text_input("Dhan Client ID (Optional)", type="password")
        provider_config["access_token"] = st.text_input("Dhan Access Token / API Key", type="password")
    elif data_provider == "Kotak Neo (NSE API)":
        provider_config["api_key"] = st.text_input("Kotak Neo Consumer / API Key", type="password")
        provider_config["access_token"] = st.text_input("Kotak Neo Session / Access Token", type="password")
    elif data_provider == "Angel One SmartAPI (NSE API)":
        provider_config["api_key"] = st.text_input("SmartAPI Key", type="password")
        provider_config["client_id"] = st.text_input("Angel Client Code", type="password")
    elif data_provider == "Zerodha Kite (NSE API)":
        provider_config["api_key"] = st.text_input("Kite API Key", type="password")
        provider_config["access_token"] = st.text_input("Kite Access Token", type="password")
    elif data_provider == "Twelve Data / Alpha Vantage":
        provider_config["api_key"] = st.text_input("Market Data API Key", type="password")
    else:
        st.caption("yfinance active hai — iske liye kisi API key ki zaroorat nahi.")

    st.divider()
    st.header("Engine Settings")
    timeframe = st.selectbox("Execution Timeframe", ["1m", "5m", "15m", "1h"], index=1)
    use_live = st.checkbox("Real Market Data (yfinance)", value=True)
    use_mtf = st.checkbox("Multi-Timeframe (MTF) Bias Filter", value=True)
    swing_len = st.slider("Swing Lookback Candles", min_value=2, max_value=8, value=3)
    refresh_sec = st.slider("Live Cycle Interval (sec)", min_value=5, max_value=30, value=10)

    st.divider()
    st.subheader("Chart Overlays (SMC + ICT + VWAP)")
    show_vwap = st.checkbox("Show VWAP Line", value=True)
    show_ote = st.checkbox("Show 62%-79% OTE Zone", value=True)
    show_fvg = st.checkbox("Show Active FVG & 50% Mid", value=True)
    show_gaps = st.checkbox("Show NDOG / NWOG Gap Lines", value=True)

    st.divider()
    st.subheader("Position Size / Risk Calculator")
    capital = st.number_input("Capital (INR / USD)", min_value=1000.0, value=100000.0, step=5000.0)
    risk_pct = st.slider("Risk Per Trade (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)
    lot_size = st.number_input("Lot / Contract Size (1 for Equity)", min_value=1, value=1, step=1)

    st.divider()
    st.subheader("Screen & Chart Lock")
    view_mode = st.radio(
        "Screen Layout Mode",
        ["Split View (Chart + AI)", "Full Width Chart (AI Neeche)", "Chart & Concepts Only"],
        index=1,
    )
    chart_height = st.slider("Chart Height (px)", min_value=450, max_value=950, value=560, step=25)

    st.divider()
    st.subheader("AI Co-Pilot Settings")
    api_key = st.text_input(
        "AI API Key (Optional)",
        type="password",
        help="Key daalne par LLM jawab dega; khali rakhne par local code + live snapshot analyzer chalega.",
    )
    show_code = st.checkbox("Mere SMC Rules Code Dikhao")


def run_analysis_cycle(tick_val: int):
    ltf_df = get_market_data(
        symbol,
        timeframe,
        bars=120,
        seed_offset=tick_val,
        use_live=use_live,
        data_provider=data_provider,
        provider_config=provider_config,
    )
    htf_df = (
        get_market_data(
            symbol,
            HTF_MAP.get(timeframe, "1h"),
            bars=80,
            seed_offset=tick_val,
            use_live=use_live,
            data_provider=data_provider,
            provider_config=provider_config,
        )
        if use_mtf
        else None
    )
    snap_out = analyze_smc(
        ltf_df,
        swing_lookback=swing_len,
        htf_df=htf_df,
        symbol=symbol,
        timeframe=timeframe,
    )
    return ltf_df, snap_out


st.markdown("### Pro SMC + ICT + Institutional AI Trading Engine")

b1, b2, b3, b_space = st.columns([1.4, 1.3, 1.6, 5.7])
with b1:
    if st.button("▶ START", type="primary", use_container_width=True):
        st.session_state.is_running = True
        st.rerun()
with b2:
    if st.button("⏹ STOP", use_container_width=True):
        st.session_state.is_running = False
        st.rerun()
with b3:
    if st.button("⏭ 1 Step Run", use_container_width=True):
        st.session_state.tick += 1
        st.session_state.active_bundle = run_analysis_cycle(st.session_state.tick)


@st.fragment(run_every=refresh_sec if st.session_state.is_running else None)
def live_dashboard_fragment():
    if st.session_state.is_running:
        st.session_state.tick += 1
        st.session_state.active_bundle = run_analysis_cycle(st.session_state.tick)

    df, snap = st.session_state.active_bundle
    dec = int(snap.get("decimals", 2))
    source_badge = str(df["data_source"].iloc[-1]) if "data_source" in df.columns else "Unknown"
    engine_state = "🟢 LIVE RUNNING" if st.session_state.is_running else "⏸ STOPPED (START Dabayein)"

    max_risk_amt = round(capital * (risk_pct / 100.0), 2)
    risk_per_unit = max(abs(float(snap["entry"]) - float(snap["stop_loss"])), 1e-6)
    raw_qty = max_risk_amt / risk_per_unit
    pos_qty = max(1, int(raw_qty)) if lot_size == 1 else max(1, int(raw_qty // lot_size))
    effective_units = pos_qty * lot_size
    est_reward_t1 = round(effective_units * abs(float(snap["target_1"]) - float(snap["entry"])), 2)

    st.caption(
        f"Engine: **{engine_state}** | Data: **{source_badge}** | "
        f"Tick: `{st.session_state.tick}` | Symbol: `{symbol}` (`{timeframe}`) | "
        f"MTF Bias: **{snap['htf_bias']}** | AMD: **{snap.get('amd_phase', 'N/A')}** | "
        f"Killzone: **{snap.get('ict_killzone', snap.get('session_name', 'N/A'))}**"
    )

    m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
    m1.metric("Last Price", f"{snap['last_close']:.{dec}f}")
    m2.metric("Signal", snap["signal"], snap["effective_bias"])
    m3.metric("Confluence", f"{snap['confluence_score']}/100")
    m4.metric("Win-Est", f"{snap['win_prob']}%", snap["conviction_tag"])
    m5.metric("EV / R:R (T1)", f"{snap['ev_r']:+.2f}R", f"1:{snap['rr_t1']}")
    m6.metric("Vol Ratio", f"{snap['vol_ratio']}x")
    m7.metric("ATR", f"{snap['atr']:.{dec}f}")

    st.success(
        f"### {snap['stage']} — `{snap['action_call']}`\n"
        f"**Age Kya Karna Hai:**\n\n{snap['next_action']}"
    )

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Max Risk Budget", f"{max_risk_amt:,.2f}")
    r2.metric("Risk / Unit", f"{risk_per_unit:.{dec}f}")
    r3.metric("Suggested Size", f"{pos_qty} {'lots' if lot_size > 1 else 'qty'}")
    r4.metric("Est. Profit @ T1", f"{est_reward_t1:,.2f}")

    def render_chart_and_concepts():
        fig = go.Figure(
            data=[
                go.Candlestick(
                    x=df["timestamp"].astype(str),
                    open=df["open"],
                    high=df["high"],
                    low=df["low"],
                    close=df["close"],
                    name=symbol,
                )
            ]
        )

        if show_vwap:
            fig.add_hline(
                y=snap["vwap"],
                line_dash="solid",
                line_width=1.8,
                line_color="yellow",
                annotation_text=f"VWAP ({snap['vwap']:.{dec}f})",
                annotation_position="top left",
            )

        fig.add_hline(y=snap["recent_sh"], line_dash="dash", line_color="orange", annotation_text="Buy-Side Liquidity")
        fig.add_hline(y=snap["recent_sl"], line_dash="dash", line_color="cyan", annotation_text="Sell-Side Liquidity")
        fig.add_hline(y=snap["equilibrium"], line_dash="dot", line_color="gray", annotation_text="50% Equilibrium")

        if show_gaps:
            if snap.get("ndog_mid") is not None:
                fig.add_hline(
                    y=snap["ndog_mid"],
                    line_dash="dashdot",
                    line_color="violet",
                    annotation_text=f"NDOG Mid ({snap['ndog_mid']:.{dec}f})",
                    annotation_position="bottom right",
                )
            if snap.get("nwog_mid") is not None:
                fig.add_hline(
                    y=snap["nwog_mid"],
                    line_dash="longdashdot",
                    line_color="gold",
                    annotation_text=f"NWOG Mid ({snap['nwog_mid']:.{dec}f})",
                    annotation_position="top right",
                )

        if show_ote:
            if snap["effective_bias"] == "Bearish":
                o_low, o_high = snap["bear_ote"]
                fig.add_hrect(
                    y0=o_low, y1=o_high,
                    fillcolor="rgba(255, 165, 0, 0.14)", line_width=1, line_dash="dot", line_color="orange",
                    annotation_text="Bearish OTE (62-79%)", annotation_position="top right",
                )
            else:
                o_low, o_high = snap["bull_ote"]
                fig.add_hrect(
                    y0=o_low, y1=o_high,
                    fillcolor="rgba(0, 220, 180, 0.14)", line_width=1, line_dash="dot", line_color="teal",
                    annotation_text="Bullish OTE (62-79%)", annotation_position="bottom right",
                )

        if snap["active_bull_ob"]:
            ob = snap["active_bull_ob"]
            fig.add_hrect(
                y0=ob["low"], y1=ob["high"],
                fillcolor="rgba(0, 200, 100, 0.20)", line_width=1, line_color="green",
                annotation_text="Bullish OB", annotation_position="bottom left",
            )

        if snap["active_bear_ob"]:
            ob = snap["active_bear_ob"]
            fig.add_hrect(
                y0=ob["low"], y1=ob["high"],
                fillcolor="rgba(255, 70, 70, 0.20)", line_width=1, line_color="red",
                annotation_text="Bearish OB", annotation_position="top left",
            )

        if show_fvg:
            if snap["active_bull_fvg"]:
                fvg = snap["active_bull_fvg"]
                fig.add_hrect(
                    y0=fvg["bottom"], y1=fvg["top"],
                    fillcolor="rgba(80, 200, 255, 0.13)", line_width=1, line_color="deepskyblue",
                    annotation_text=f"Bull FVG (50%: {fvg['mid50']})", annotation_position="bottom left",
                )
            if snap["active_bear_fvg"]:
                fvg = snap["active_bear_fvg"]
                fig.add_hrect(
                    y0=fvg["bottom"], y1=fvg["top"],
                    fillcolor="rgba(255, 110, 180, 0.13)", line_width=1, line_color="hotpink",
                    annotation_text=f"Bear FVG (50%: {fvg['mid50']})", annotation_position="top left",
                )

        fig.add_hline(y=snap["stop_loss"], line_dash="dot", line_color="red", annotation_text="SL")
        fig.add_hline(y=snap["target_1"], line_dash="dot", line_color="lime", annotation_text="Target 1")

        fig.update_xaxes(type="category", nticks=12)
        fig.update_layout(
            height=chart_height,
            autosize=True,
            xaxis_rangeslider_visible=False,
            template="plotly_dark",
            margin=dict(l=10, r=10, t=35, b=10),
            title=f"{symbol} ({timeframe} | MTF: {snap['htf_bias']} | AMD: {snap.get('amd_phase', 'N/A')}) — {source_badge}",
        )
        st.plotly_chart(
            fig,
            use_container_width=True,
            key="smc_main_candlestick_chart",
            config={"displayModeBar": True, "scrollZoom": True},
        )

        st.subheader("Complete Institutional, SMC & ICT Concept Matrix")
        concepts_rows = [
            {"Concept": k, "Live Reading": str(v)}
            for k, v in snap.get("concepts_used", {}).items()
        ]
        concepts_rows.append(
            {
                "Concept": "Trade Plan & Size (Entry / SL / T1 / T2 / Size)",
                "Live Reading": f"{snap['entry']} / {snap['stop_loss']} / {snap['target_1']} / {snap['target_2']} | {pos_qty}",
            }
        )
        st.table(concepts_rows)

    def render_ai_copilot():
        st.subheader("AI Trading Co-Pilot (SMC + ICT + MTF + VWAP + Live Market)")
        st.caption("Poochhein ki abhi BUY ya SELL kab banega, invalidation kya hai, aur kaunse SMC/ICT concepts active hain.")

        quick_prompt = st.selectbox(
            "Turant poochne wale sawal:",
            [
                "Abhi BUY ya SELL kab karna chahiye aur kis confirmation ka wait karoon?",
                "MTF bias, ICT killzone/AMD, VWAP, liquidity sweep aur OB/FVG/OTE ke hisaab se setup kaisa hai?",
                "Stop-Loss invalidation aur Target 1/2 ka exact logic kya hai?",
            ],
        )
        if st.button("AI Se Poocho", use_container_width=True):
            ans = ask_smc_ai(quick_prompt, snap, symbol, timeframe, api_key=api_key)
            st.session_state.chat_history.append(("user", quick_prompt))
            st.session_state.chat_history.append(("assistant", ans))

        custom_q = st.chat_input("Yahan apna sawal likhein...")
        if custom_q:
            ans = ask_smc_ai(custom_q, snap, symbol, timeframe, api_key=api_key)
            st.session_state.chat_history.append(("user", custom_q))
            st.session_state.chat_history.append(("assistant", ans))

        chat_container = st.container(height=420)
        with chat_container:
            for role, text in st.session_state.chat_history[-8:]:
                with st.chat_message(role):
                    st.markdown(text)

    if view_mode == "Split View (Chart + AI)":
        left_col, right_col = st.columns([1.65, 1.0])
        with left_col:
            render_chart_and_concepts()
        with right_col:
            render_ai_copilot()
    elif view_mode == "Full Width Chart (AI Neeche)":
        render_chart_and_concepts()
        st.divider()
        render_ai_copilot()
    else:
        render_chart_and_concepts()


live_dashboard_fragment()

if show_code:
    with st.expander("Aapka Active SMC Code (`smc_engine.py`)", expanded=True):
        st.code(get_code_rules_summary(), language="python")
