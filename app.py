import re
import time
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  STYLES
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

*, html, body { font-family: 'Plus Jakarta Sans', sans-serif !important; }

/* ── App shell ── */
.stApp {
    background-color: #F8F9FC;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E8EAF0;
}
[data-testid="stSidebar"] .block-container { padding: 2rem 1.5rem; }

.sidebar-logo {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 0 0 24px;
    border-bottom: 1px solid #E8EAF0;
    margin-bottom: 24px;
}
.sidebar-logo-icon {
    width: 42px; height: 42px;
    background: linear-gradient(135deg, #6C63FF, #3ECFCF);
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px;
}
.sidebar-logo-text { font-size: 1rem; font-weight: 700; color: #1A1D2E; line-height: 1.2; }
.sidebar-logo-sub  { font-size: 0.72rem; color: #8B8FA8; font-weight: 500; }

.sidebar-section-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #8B8FA8;
    margin: 20px 0 10px;
}

/* ── Main content ── */
.main-header {
    background: linear-gradient(135deg, #6C63FF 0%, #3ECFCF 100%);
    border-radius: 20px;
    padding: 36px 40px;
    margin-bottom: 28px;
    color: white;
    position: relative;
    overflow: hidden;
}
.main-header::before {
    content: "";
    position: absolute;
    top: -40px; right: -40px;
    width: 200px; height: 200px;
    background: rgba(255,255,255,0.07);
    border-radius: 50%;
}
.main-header::after {
    content: "";
    position: absolute;
    bottom: -60px; right: 60px;
    width: 150px; height: 150px;
    background: rgba(255,255,255,0.05);
    border-radius: 50%;
}
.main-header h1 { font-size: 1.9rem; font-weight: 800; margin: 0 0 6px; letter-spacing: -0.02em; }
.main-header p  { font-size: 0.95rem; margin: 0; opacity: 0.85; font-weight: 500; }

/* ── Quick action pills ── */
.qa-grid { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 24px; }
.qa-pill {
    background: #FFFFFF;
    border: 1.5px solid #E8EAF0;
    border-radius: 100px;
    padding: 8px 18px;
    font-size: 0.82rem;
    font-weight: 600;
    color: #3D3F56;
    cursor: pointer;
    transition: all 0.2s;
    white-space: nowrap;
}
.qa-pill:hover {
    border-color: #6C63FF;
    color: #6C63FF;
    background: #F3F2FF;
}

/* ── Chat window ── */
.chat-window {
    background: #FFFFFF;
    border: 1px solid #E8EAF0;
    border-radius: 20px;
    padding: 28px;
    min-height: 420px;
    margin-bottom: 20px;
}
.chat-empty {
    text-align: center;
    padding: 60px 20px;
    color: #B0B3C6;
}
.chat-empty .icon { font-size: 3rem; margin-bottom: 12px; }
.chat-empty p { font-size: 0.95rem; margin: 0; font-weight: 500; }

/* ── Message bubbles ── */
.msg-row { display: flex; align-items: flex-end; gap: 12px; margin-bottom: 20px; }
.msg-row.user { flex-direction: row-reverse; }

.avatar {
    width: 36px; height: 36px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; flex-shrink: 0;
}
.avatar.bot  { background: linear-gradient(135deg,#6C63FF,#3ECFCF); }
.avatar.user { background: linear-gradient(135deg,#FF6584,#FF8C60); }

.bubble {
    max-width: 72%;
    padding: 14px 18px;
    border-radius: 18px;
    font-size: 0.92rem;
    line-height: 1.7;
}
.bubble.bot {
    background: #F3F2FF;
    color: #1A1D2E;
    border-bottom-left-radius: 4px;
}
.bubble.user {
    background: linear-gradient(135deg, #6C63FF, #3ECFCF);
    color: #FFFFFF;
    border-bottom-right-radius: 4px;
}

.msg-time {
    font-size: 0.72rem;
    color: #B0B3C6;
    margin-top: 4px;
    font-weight: 500;
}
.msg-row.user .msg-time { text-align: right; }

/* ── Input area ── */
.input-card {
    background: #FFFFFF;
    border: 1.5px solid #E8EAF0;
    border-radius: 16px;
    padding: 16px 20px;
    transition: border-color 0.2s;
}
.input-card:focus-within { border-color: #6C63FF; }

.stTextArea textarea {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
    font-size: 0.95rem !important;
    color: #1A1D2E !important;
    resize: none !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #6C63FF, #3ECFCF) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 0.88rem !important;
    padding: 10px 22px !important;
    letter-spacing: 0.01em !important;
    transition: opacity 0.2s, transform 0.1s !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}
.stButton > button:hover  { opacity: 0.88 !important; transform: translateY(-1px) !important; }
.stButton > button:active { transform: translateY(0) !important; }

/* secondary button */
div[data-testid="column"]:last-child .stButton > button {
    background: #F3F2FF !important;
    color: #6C63FF !important;
}

/* ── Sidebar widgets ── */
.stTextInput input, .stSelectbox select {
    border-radius: 10px !important;
    border: 1.5px solid #E8EAF0 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.88rem !important;
}
.stSlider > div > div > div { background: #6C63FF !important; }

/* ── Status badges ── */
.badge-success {
    display: inline-block;
    background: #ECFDF5; color: #059669;
    border: 1px solid #A7F3D0;
    border-radius: 100px;
    padding: 4px 14px;
    font-size: 0.78rem;
    font-weight: 600;
}
.badge-warning {
    display: inline-block;
    background: #FFFBEB; color: #D97706;
    border: 1px solid #FDE68A;
    border-radius: 100px;
    padding: 4px 14px;
    font-size: 0.78rem;
    font-weight: 600;
}

/* ── Stats row ── */
.stats-row { display: flex; gap: 14px; margin-bottom: 20px; }
.stat-card {
    flex: 1;
    background: #FFFFFF;
    border: 1px solid #E8EAF0;
    border-radius: 14px;
    padding: 16px 20px;
    text-align: center;
}
.stat-num  { font-size: 1.5rem; font-weight: 800; color: #6C63FF; line-height: 1; }
.stat-lbl  { font-size: 0.75rem; color: #8B8FA8; font-weight: 600; margin-top: 4px; }

/* ── Divider ── */
hr { border: none; border-top: 1px solid #E8EAF0 !important; margin: 20px 0 !important; }

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert AI Study Assistant. Your role is to help students learn effectively.

Guidelines:
- Explain concepts clearly with real-world analogies
- Structure responses with headers, bullet points, and examples where helpful
- Create detailed study plans when requested
- Generate well-formatted quizzes with answer keys
- Provide step-by-step problem solving with clear reasoning
- Use encouraging, professional language
- Adapt complexity to the student's apparent level
- Keep responses focused and actionable"""

QUICK_ACTIONS = [
    ("📋 Study Plan",     "Create a structured 7-day study plan for learning [TOPIC]. Include daily objectives, resources, and review sessions."),
    ("🧪 Practice Quiz",  "Generate 5 practice questions on [TOPIC] with multiple choice options, correct answers, and explanations."),
    ("💡 Explain Topic",  "Explain [TOPIC] clearly using a real-world analogy. Include key concepts, common misconceptions, and 3 main takeaways."),
    ("📌 Quick Summary",  "Give me a concise summary of [TOPIC] with the most important points in bullet format."),
    ("🧠 Memory Tips",    "Teach me effective mnemonics and memorisation techniques specifically for [TOPIC]."),
    ("🔢 Solve Step-by-Step", "Walk me through solving [PROBLEM] step by step with clear explanations at each stage."),
]

SUBJECTS = [
    "General", "Mathematics", "Physics", "Chemistry",
    "Biology", "Computer Science", "History",
    "Literature", "Economics", "Engineering",
]

# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────
if "messages"      not in st.session_state: st.session_state.messages      = []
if "chain"         not in st.session_state: st.session_state.chain          = None
if "history_store" not in st.session_state: st.session_state.history_store  = {}
if "session_id"    not in st.session_state: st.session_state.session_id     = "s0"
if "active"        not in st.session_state: st.session_state.active         = False
if "prefill"       not in st.session_state: st.session_state.prefill        = ""
if "total_tokens"  not in st.session_state: st.session_state.total_tokens   = 0

# ─────────────────────────────────────────────
#  LANGCHAIN HELPERS
# ─────────────────────────────────────────────
def get_history(sid: str) -> InMemoryChatMessageHistory:
    if sid not in st.session_state.history_store:
        st.session_state.history_store[sid] = InMemoryChatMessageHistory()
    return st.session_state.history_store[sid]

def build_chain(api_key: str, temperature: float) -> RunnableWithMessageHistory:
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=api_key,
        temperature=temperature,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])
    return RunnableWithMessageHistory(
        prompt | llm,
        get_history,
        input_messages_key="input",
        history_messages_key="history",
    )

def get_response(user_msg: str) -> str:
    try:
        result = st.session_state.chain.invoke(
            {"input": user_msg},
            config={"configurable": {"session_id": st.session_state.session_id}},
        )
        text = result.content if hasattr(result, "content") else str(result)
        return re.sub(r'\n{3,}', '\n\n', text).strip()
    except Exception as e:
        return f"**Error:** {e}\n\nPlease verify your API key and try again."

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div class="sidebar-logo-icon">🎓</div>
        <div>
            <div class="sidebar-logo-text">Study Assistant</div>
            <div class="sidebar-logo-sub">Powered by Google Gemini</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">Configuration</div>', unsafe_allow_html=True)

    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="AIza...",
        help="Get your free key at aistudio.google.com",
    )

    subject = st.selectbox("Subject Focus", SUBJECTS)

    temperature = st.slider(
        "Response Style",
        min_value=0.0, max_value=1.0, value=0.5, step=0.1,
        help="0 = Precise & factual   |   1 = Creative & detailed",
    )

    st.markdown("")
    start = st.button("▶  Start New Session", use_container_width=True)

    if start:
        if not api_key.strip():
            st.error("API key is required.")
        else:
            try:
                new_sid = f"s{int(time.time())}"
                st.session_state.chain          = build_chain(api_key.strip(), temperature)
                st.session_state.session_id     = new_sid
                st.session_state.history_store  = {}
                st.session_state.messages       = []
                st.session_state.active         = True
                st.session_state.total_tokens   = 0
                st.success("Session started!")
            except Exception as e:
                st.error(f"Failed: {e}")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section-label">Session Info</div>', unsafe_allow_html=True)

    status_html = (
        '<span class="badge-success">● Active</span>'
        if st.session_state.active else
        '<span class="badge-warning">● Not started</span>'
    )
    st.markdown(status_html, unsafe_allow_html=True)
    st.markdown(f"**Subject:** {subject}")
    st.markdown(f"**Messages:** {len(st.session_state.messages)}")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section-label">How to use</div>', unsafe_allow_html=True)
    st.caption("1. Paste your Gemini API key above")
    st.caption("2. Choose a subject and style")
    st.caption("3. Click **Start New Session**")
    st.caption("4. Use Quick Actions or type freely")
    st.caption("5. Replace `[TOPIC]` in templates with your subject")

# ─────────────────────────────────────────────
#  MAIN LAYOUT
# ─────────────────────────────────────────────
st.markdown(f"""
<div class="main-header">
    <h1>🎓 Personal AI Study Assistant</h1>
    <p>Ask questions, get explanations, build study plans — all in one place.</p>
</div>
""", unsafe_allow_html=True)

# Stats
n_msg   = len(st.session_state.messages)
n_user  = sum(1 for m in st.session_state.messages if m["role"] == "user")
n_bot   = n_msg - n_user

col1, col2, col3, col4 = st.columns(4)
for col, num, label in [
    (col1, n_user, "Questions Asked"),
    (col2, n_bot,  "Answers Given"),
    (col3, n_msg,  "Total Messages"),
    (col4, subject, "Subject"),
]:
    with col:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-num">{num}</div>
            <div class="stat-lbl">{label}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# ── Quick Actions ─────────────────────────────
st.markdown("**Quick Actions**")
qa_cols = st.columns(len(QUICK_ACTIONS))
for col, (label, template) in zip(qa_cols, QUICK_ACTIONS):
    with col:
        if st.button(label, key=f"qa_{label}", use_container_width=True):
            st.session_state.prefill = template

st.markdown("<hr>", unsafe_allow_html=True)

# ── Chat window ───────────────────────────────
if not st.session_state.messages:
    st.markdown("""
    <div class="chat-window">
        <div class="chat-empty">
            <div class="icon">💬</div>
            <p>Your conversation will appear here.<br>Start a session from the sidebar to begin.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    chat_html = '<div class="chat-window">'
    for msg in st.session_state.messages:
        role     = msg["role"]
        content  = msg["content"].replace("\n", "<br>")
        ts       = msg.get("ts", "")
        if role == "user":
            chat_html += f"""
            <div class="msg-row user">
                <div class="avatar user">🧑</div>
                <div>
                    <div class="bubble user">{content}</div>
                    <div class="msg-time">{ts}</div>
                </div>
            </div>"""
        else:
            chat_html += f"""
            <div class="msg-row">
                <div class="avatar bot">🤖</div>
                <div>
                    <div class="bubble bot">{content}</div>
                    <div class="msg-time">{ts}</div>
                </div>
            </div>"""
    chat_html += "</div>"
    st.markdown(chat_html, unsafe_allow_html=True)

# ── Input ─────────────────────────────────────
prefill = st.session_state.pop("prefill", "")

with st.form("input_form", clear_on_submit=True):
    user_input = st.text_area(
        "Message",
        value=prefill,
        placeholder="Ask a question, request a study plan, or pick a Quick Action above …",
        height=90,
        label_visibility="collapsed",
    )
    send_col, clear_col = st.columns([6, 1])
    with send_col:
        send = st.form_submit_button("Send Message →", use_container_width=True)
    with clear_col:
        clear = st.form_submit_button("Clear", use_container_width=True)

if clear:
    st.session_state.messages      = []
    st.session_state.history_store = {}
    st.rerun()

if send and user_input.strip():
    if not st.session_state.active:
        st.warning("Please start a session from the sidebar first.")
    else:
        ts = time.strftime("%H:%M")
        st.session_state.messages.append({"role": "user", "content": user_input.strip(), "ts": ts})
        with st.spinner("Thinking …"):
            reply = get_response(user_input.strip())
        st.session_state.messages.append({"role": "assistant", "content": reply, "ts": time.strftime("%H:%M")})
        st.rerun()
