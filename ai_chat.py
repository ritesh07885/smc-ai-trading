import inspect
import json
import os
import smc_engine

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


def get_code_rules_summary() -> str:
    try:
        return inspect.getsource(smc_engine.analyze_smc)
    except Exception as e:
        return f"Code read error: {e}"


def ask_smc_ai(user_question, snapshot, symbol, timeframe, api_key=""):
    if not snapshot:
        return "Pehle START ya 1 Step Run dabayein."

    dec = int(snapshot.get("decimals", 5))
    price = snapshot.get("last_close", 0)
    sl = snapshot.get("stop_loss", price)
    t1 = snapshot.get("target_1", price)
    t2 = snapshot.get("target_2", price)
    score = snapshot.get("confluence_score", 0)
    rr = snapshot.get("rr_t1", 0)
    next_action = snapshot.get("next_action", "")

    key = (api_key or "").strip() or os.getenv("OPENAI_API_KEY", "").strip()

    if key and OpenAI is not None:
        try:
            client = OpenAI(api_key=key)
            prompt = (
                f"Symbol: {symbol} ({timeframe})\n"
                f"Snapshot: {json.dumps({k: v for k, v in snapshot.items() if k != 'next_action'}, default=str)}\n"
                f"Next Action: {next_action}\n"
                f"Code Rules:\n{get_code_rules_summary()}\n"
                f"Question: {user_question}"
            )
            res = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an advanced SMC + ICT-aligned Institutional Trading & Risk AI Co-Pilot. "
                            "Reply in clear Hinglish grounded in the user's Python rules, live snapshot, "
                            "confluence score, premium/discount/OTE zones, liquidity sweeps, and strict risk management."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.25,
            )
            return res.choices[0].message.content
        except Exception as e:
            return f"AI API Error ({e})\n\n**Local AI Co-Pilot Guidance:**\n{next_action}"

    return (
        f"**[{symbol} | {timeframe}] Confluence: `{score}/100` | Est. R:R: `1:{rr}`**\n"
        f"- **Price & Zone:** `{price:.{dec}f}` | `{snapshot.get('zone_pos')}` | `{snapshot.get('structure')}` (`{snapshot.get('bias')}`)\n"
        f"- **Liquidity & Disp.:** `{snapshot.get('sweep_status')}` | Disp: `{'Yes' if snapshot.get('displacement') else 'No'}`\n"
        f"- **Vol / OI:** `{snapshot.get('vol_ratio')}x` | `{snapshot.get('oi_signal')}`\n"
        f"- **Levels:** Entry `~{snapshot.get('entry', price):.{dec}f}` | SL `{sl:.{dec}f}` | T1 `{t1:.{dec}f}` | T2 `{t2:.{dec}f}`\n\n"
        f"**Age Kya Karna Hai:**\n{next_action}"
    )