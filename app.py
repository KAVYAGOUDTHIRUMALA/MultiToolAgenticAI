import streamlit as st
import requests
import json
from groq import Groq

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Stock AI Agent", page_icon="📈", layout="centered")

st.markdown("""
<style>
.step-plan   { background:#1e2d3d; border:1px solid #2c5282; border-radius:10px; padding:10px 14px; margin:4px 0; color:#90cdf4; font-size:13px; }
.step-action { background:#2d2011; border:1px solid #744210; border-radius:10px; padding:10px 14px; margin:4px 0; color:#f6ad55; font-size:13px; }
.step-observe{ background:#1c2e1c; border:1px solid #276749; border-radius:10px; padding:10px 14px; margin:4px 0; color:#9ae6b4; font-size:13px; }
.step-output { background:#1a1f2e; border:1px solid #4a5568; border-radius:10px; padding:10px 14px; margin:4px 0; color:#e2e8f0; font-size:14px; font-weight:500; }
</style>
""", unsafe_allow_html=True)

st.title("📈 Stock AI Agent")
st.caption("Powered by Groq LLM + Alpha Vantage")

# ── Sidebar: API Keys ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔑 API Keys")
    groq_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
    av_key   = st.text_input("Alpha Vantage API Key", type="password", placeholder="Your AV key")
    st.markdown("---")
    st.markdown("**Get keys:**")
    st.markdown("- [Groq Console](https://console.groq.com)")
    st.markdown("- [Alpha Vantage](https://www.alphavantage.co/support/#api-key)")
    st.markdown("---")
    st.markdown("**Try asking:**")
    st.markdown("- What is Apple's stock price?")
    st.markdown("- How is Tesla doing today?")
    st.markdown("- Compare MSFT and GOOGL")
    st.markdown("- INFY stock price")

# ── Alpha Vantage tool ────────────────────────────────────────────────────────
def get_stock_price(ticker: str, api_key: str) -> str:
    try:
        ticker = ticker.strip().upper()
        url = (
            f"https://www.alphavantage.co/query"
            f"?function=GLOBAL_QUOTE&symbol={ticker}&apikey={api_key}"
        )
        r = requests.get(url, timeout=10)
        data = r.json()

        quote = data.get("Global Quote", {})
        if not quote or not quote.get("05. price"):
            return f"No data found for '{ticker}'. Check the ticker symbol (e.g. AAPL, TSLA, MSFT)."

        price  = float(quote["05. price"])
        change = float(quote["09. change"])
        pct    = float(quote["10. change percent"].replace("%", ""))
        vol    = int(float(quote.get("06. volume", 0)))
        arrow  = "▲" if change >= 0 else "▼"

        return (
            f"{ticker}: ${price:.2f} {arrow} {abs(pct):.2f}% "
            f"(Change: ${change:+.2f}, Volume: {vol:,})"
        )
    except Exception as e:
        return f"Error fetching {ticker}: {str(e)}"

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a helpful AI stock market assistant.
You work in plan → action → observe → output mode.

Output ONLY valid JSON, one step at a time:
{"step":"plan","content":"your reasoning"}
{"step":"action","function":"get_stock_price","input":"TICKER"}
{"step":"observe","output":"..."}
{"step":"output","content":"your final friendly answer"}

Available tool:
- get_stock_price: input must be a valid ticker symbol (e.g. AAPL, TSLA, MSFT, GOOGL, AMZN, META, NVDA, INFY, TCS.BSE)

Common ticker mappings:
Apple=AAPL, Tesla=TSLA, Microsoft=MSFT, Google=GOOGL, Amazon=AMZN,
Meta=META, Nvidia=NVDA, Netflix=NFLX, Infosys=INFY, TCS=TCS.BSE,
Reliance=RELIANCE.BSE, Wipro=WIT, IBM=IBM, Intel=INTC, AMD=AMD

Rules:
- Always plan first before taking action.
- For compare requests, fetch one ticker at a time with separate action steps.
- End every conversation with a friendly output step summarizing insights.
- Never skip the plan step."""

# ── Agent loop ────────────────────────────────────────────────────────────────
def run_agent(user_query: str, groq_key: str, av_key: str):
    client = Groq(api_key=groq_key)
    history = [{"role": "system", "content": SYSTEM_PROMPT},
               {"role": "user",   "content": user_query}]

    steps_placeholder = st.empty()
    steps_html = ""

    for _ in range(10):
        with st.spinner("Thinking..."):
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=history,
                temperature=0.1,
                max_tokens=400,
                response_format={"type": "json_object"}
            )

        raw = response.choices[0].message.content
        history.append({"role": "assistant", "content": raw})

        try:
            parsed = json.loads(raw)
        except Exception:
            st.write(raw)
            break

        step = parsed.get("step")

        if step == "plan":
            steps_html += f'<div class="step-plan">🧠 <b>Plan:</b> {parsed.get("content","")}</div>'
            steps_placeholder.markdown(steps_html, unsafe_allow_html=True)
            continue

        if step == "action":
            ticker = parsed.get("input", "")
            fn     = parsed.get("function", "")
            steps_html += f'<div class="step-action">🛠️ <b>Calling:</b> {fn}(<code>{ticker}</code>)</div>'
            steps_placeholder.markdown(steps_html, unsafe_allow_html=True)

            obs = get_stock_price(ticker, av_key)
            steps_html += f'<div class="step-observe">📊 <b>Result:</b> {obs}</div>'
            steps_placeholder.markdown(steps_html, unsafe_allow_html=True)

            history.append({"role": "user", "content": json.dumps({"step": "observe", "output": obs})})
            continue

        if step == "output":
            steps_html += f'<div class="step-output">🤖 {parsed.get("content","")}</div>'
            steps_placeholder.markdown(steps_html, unsafe_allow_html=True)
            break

        st.write(raw)
        break

# ── Chat UI ───────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)

# Quick buttons
col1, col2, col3, col4 = st.columns(4)
quick = None
with col1:
    if st.button("🍎 AAPL"):    quick = "What is Apple stock price?"
with col2:
    if st.button("🚗 Tesla"):   quick = "How is Tesla doing today?"
with col3:
    if st.button("📊 MSFT"):    quick = "Microsoft stock price"
with col4:
    if st.button("🔁 Compare"): quick = "Compare GOOGL and META"

prompt = st.chat_input("Ask about any stock... e.g. What is Apple's price?") or quick

if prompt:
    if not groq_key or not av_key:
        st.warning("⚠️ Please enter both API keys in the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            run_agent(prompt, groq_key, av_key)

        st.session_state.messages.append({"role": "assistant", "content": f"*(query: {prompt})*"})