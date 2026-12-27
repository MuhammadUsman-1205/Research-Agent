import streamlit as st

from agent import DEPTHS, run_research

st.set_page_config(page_title="Research Desk", page_icon="🔎", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,800&display=swap');
h1, h2, h3 {font-family: 'Bricolage Grotesque', sans-serif !important; letter-spacing: -.02em;}
.hero {background: #14213D; border-radius: 24px 24px 24px 4px; padding: 2.4rem 2rem; margin-bottom: 1.5rem;}
.hero h1 {color: #fff; font-size: clamp(2rem, 6vw, 3.2rem); line-height: 1.05; padding: 0;}
.hero p {color: #C9D2F0; margin: .8rem 0 0; font-size: 1.05rem;}
.hero .bar {width: 96px; height: 10px; background: #FFD84D; margin-top: 1.2rem; border-radius: 2px;}
.stButton button, .stDownloadButton button {border-radius: 12px; min-height: 2.8rem; font-weight: 600;}
</style>
<div class="hero"><h1>What should we look into?</h1>
<p>Type a topic. Your AI researcher searches the web and writes a report with sources.</p>
<div class="bar"></div></div>
""", unsafe_allow_html=True)


def get_secret_key() -> str:
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:  # no secrets file
        return ""


@st.cache_data(ttl=3600, max_entries=100, show_spinner=False)
def cached_research(topic, depth, _api_key):
    # Same topic within 1 hour is reused, which saves free quota.
    return run_research(topic, depth, _api_key)


with st.sidebar:
    st.header("Settings")
    user_key = st.text_input("Your Gemini API key (optional)", type="password",
                             help="Use your own free key if the shared limit is reached.")
    st.link_button("Get a free key", "https://aistudio.google.com/apikey")

examples = ["AI in Pakistan's education", "Solar energy at home", "Future of graphic design"]
picked = st.pills("Try an example", examples)

with st.form("research"):
    topic = st.text_area("Research topic", value=picked or "", max_chars=300,
                         placeholder="Example: How is climate change affecting Punjab's farms?")
    depth = st.segmented_control("Report length", list(DEPTHS), default="Standard")
    submitted = st.form_submit_button("Write my report", type="primary", width="stretch")

if submitted:
    api_key = user_key.strip() or get_secret_key()
    if not topic.strip():
        st.warning("Type a topic first.")
    elif not api_key:
        st.error("Add your Gemini API key in the sidebar.")
    else:
        try:
            with st.spinner("Searching and writing. This can take a minute or two."):
                st.session_state.result = cached_research(topic.strip(), depth or "Standard", api_key)
        except Exception as error:
            st.error(f"Could not finish the report. {str(error)[:400]}")

if "result" in st.session_state:
    report, model, count = st.session_state.result
    st.success(f"Report ready: {count} sources, written by {model}")
    with st.container(border=True):
        st.markdown(report)
    st.download_button("Download report", report, "research_report.md",
                       "text/markdown", width="stretch")
    st.caption("AI can make mistakes. Check important facts in the sources.")
