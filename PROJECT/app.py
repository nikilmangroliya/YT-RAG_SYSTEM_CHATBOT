import os
import re
import hashlib
import requests
from dotenv import load_dotenv
import streamlit as st
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ==========================================
# 1. PAGE CONFIG & OBSIDIAN STUDIO THEME
# ==========================================
st.set_page_config(
    page_title="TranscriptIQ — Video Intelligence",
    page_icon="IQ",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

        :root {
            --bg-dark: #090d16;
            --card-bg: rgba(17, 24, 39, 0.78);
            --card-border: rgba(99, 102, 241, 0.24);
            --text-primary: #f8fafc;
            --text-secondary: #cbd5e1;
            --text-muted: #94a3b8;
            --accent-primary: #6366f1;
            --accent-cyan: #06b6d4;
            --accent-glow: rgba(99, 102, 241, 0.22);
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--text-primary);
        }

        .stApp {
            background:
                radial-gradient(circle at 10% 10%, rgba(99, 102, 241, 0.18), transparent 38%),
                radial-gradient(circle at 90% 15%, rgba(6, 182, 212, 0.15), transparent 40%),
                radial-gradient(circle at 50% 95%, rgba(16, 185, 129, 0.10), transparent 45%),
                #090d16;
        }

        header[data-testid="stHeader"] {
            background: transparent;
        }

        .block-container {
            max-width: 1200px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }

        /* Executive Dark Glass Navbar */
        .pro-navbar {
            background: rgba(15, 23, 42, 0.82);
            backdrop-filter: blur(20px);
            border: 1px solid var(--card-border);
            border-radius: 18px;
            padding: 1.35rem 1.85rem;
            margin-bottom: 1.75rem;
            box-shadow: 0 12px 35px rgba(0, 0, 0, 0.35);
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
        }
        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 1rem;
        }
        .brand-logo-text {
            width: 46px;
            height: 46px;
            border-radius: 12px;
            background: linear-gradient(135deg, #6366f1 0%, #06b6d4 100%);
            color: #ffffff;
            display: flex;
            align-items: center;
            justify-content: center;
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 700;
            font-size: 1.2rem;
            letter-spacing: -0.03em;
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4);
            user-select: none;
        }
        .brand-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.5rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0;
            letter-spacing: -0.02em;
            line-height: 1.15;
        }
        .brand-title span {
            background: linear-gradient(90deg, #818cf8, #22d3ee);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .brand-sub {
            color: var(--text-muted);
            font-size: 0.85rem;
            font-weight: 500;
            margin-top: 0.22rem;
        }
        .nav-pills {
            display: flex;
            align-items: center;
            gap: 0.55rem;
        }
        .nav-pill {
            background: rgba(30, 41, 59, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.22);
            color: #cbd5e1;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.4rem 0.85rem;
            border-radius: 8px;
        }
        .nav-pill-live {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            color: #34d399;
            background: rgba(16, 185, 129, 0.12);
            border-color: rgba(52, 211, 153, 0.35);
        }
        .live-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10b981;
            box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.25);
        }

        /* Equal-Height Dark Cards */
        div[data-testid="stHorizontalBlock"] {
            align-items: stretch !important;
        }
        div[data-testid="stColumn"] > div {
            height: 100%;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--card-bg) !important;
            backdrop-filter: blur(20px) !important;
            border: 1px solid var(--card-border) !important;
            border-radius: 18px !important;
            box-shadow: 0 16px 40px rgba(0, 0, 0, 0.35) !important;
            padding: 1.5rem 1.65rem 2rem 1.65rem !important;
            height: 100% !important;
        }

        .panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 0.8rem;
            margin-bottom: 1.15rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
        }
        .panel-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #f8fafc;
        }
        .panel-step {
            font-size: 0.72rem;
            font-weight: 700;
            color: #22d3ee;
            background: rgba(6, 182, 212, 0.14);
            border: 1px solid rgba(34, 211, 238, 0.28);
            padding: 0.22rem 0.6rem;
            border-radius: 6px;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }

        /* Inputs & Textareas */
        div[data-testid="stTextInput"] label,
        div[data-testid="stTextArea"] label {
            color: #cbd5e1 !important;
            font-size: 0.76rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem !important;
        }
        div[data-testid="stTextInput"] input,
        div[data-testid="stTextArea"] textarea {
            background: rgba(15, 23, 42, 0.9) !important;
            border: 1px solid rgba(148, 163, 184, 0.28) !important;
            border-radius: 10px !important;
            color: #f8fafc !important;
            font-size: 0.92rem !important;
            padding: 0.68rem 0.9rem !important;
        }
        div[data-testid="stTextInput"] input:focus,
        div[data-testid="stTextArea"] textarea:focus {
            border-color: #6366f1 !important;
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.25) !important;
        }

        /* Expander Styling */
        details {
            background: rgba(15, 23, 42, 0.65) !important;
            border: 1px solid rgba(148, 163, 184, 0.2) !important;
            border-radius: 10px !important;
            margin-top: 0.75rem !important;
        }
        summary {
            color: #cbd5e1 !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
        }

        /* Buttons */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #6366f1 0%, #06b6d4 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.93rem !important;
            padding: 0.68rem 1.35rem !important;
            width: 100%;
            box-shadow: 0 8px 22px rgba(99, 102, 241, 0.35);
            transition: all 0.15s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 10px 26px rgba(6, 182, 212, 0.42);
        }

        div.stButton > button[kind="secondary"] {
            background: rgba(30, 41, 59, 0.85) !important;
            color: #e2e8f0 !important;
            border: 1px solid rgba(148, 163, 184, 0.26) !important;
            border-radius: 9px !important;
            font-size: 0.8rem !important;
            font-weight: 500 !important;
            padding: 0.45rem 0.6rem !important;
            width: 100%;
            white-space: nowrap !important;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: #22d3ee !important;
            color: #22d3ee !important;
            background: rgba(6, 182, 212, 0.12) !important;
        }

        /* Video & Metadata */
        iframe {
            border-radius: 12px !important;
            border: 1px solid rgba(148, 163, 184, 0.22) !important;
        }
        .video-meta-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-top: 0.85rem;
            margin-bottom: 0.65rem;
            padding: 0.72rem 1rem;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 10px;
            font-size: 0.82rem;
            color: var(--text-secondary);
        }
        .empty-dropzone {
            background: rgba(15, 23, 42, 0.65);
            border: 1.5px dashed rgba(99, 102, 241, 0.4);
            border-radius: 12px;
            padding: 2rem 1.35rem;
            text-align: center;
            color: var(--text-muted);
            font-size: 0.88rem;
            margin-top: 0.4rem;
        }
        .empty-dropzone strong {
            display: block;
            color: #f8fafc;
            font-size: 0.96rem;
            margin-bottom: 0.3rem;
        }

        /* Status & Answer Cards */
        .status-bar {
            background: rgba(99, 102, 241, 0.14);
            border: 1px solid rgba(99, 102, 241, 0.35);
            border-radius: 10px;
            padding: 0.88rem 1.1rem;
            margin: 1rem 0 0.75rem 0;
            color: #a5b4fc;
            font-size: 0.88rem;
            font-weight: 500;
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }
        .status-dot {
            height: 8px;
            width: 8px;
            background-color: #22d3ee;
            border-radius: 50%;
            display: inline-block;
            animation: pulseDot 1.4s infinite ease-in-out;
        }
        @keyframes pulseDot {
            0%, 100% { opacity: 0.35; transform: scale(0.9); }
            50% { opacity: 1; transform: scale(1.15); }
        }

        .answer-card {
            background: rgba(15, 23, 42, 0.92);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-left: 4px solid #22d3ee;
            border-radius: 12px;
            padding: 1.3rem 1.45rem;
            margin: 1rem 0 0.85rem 0;
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3);
        }
        .answer-question {
            font-size: 0.82rem;
            font-weight: 600;
            color: #94a3b8;
            margin-bottom: 0.6rem;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.14);
        }
        .answer-body {
            color: #f1f5f9;
            font-size: 0.96rem;
            line-height: 1.72;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 2. BACKEND: EMBEDDINGS, RETRIEVER & LLM POOL
# ==========================================
@st.cache_resource(show_spinner=False)
def get_local_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )


def fetch_transcript_from_supadata(video_id: str) -> str:
    supadata_key = os.getenv("SUPADATA_API_KEY")
    if not supadata_key:
        return ""
    try:
        res = requests.get(
            f"https://api.supadata.ai/v1/youtube/transcript?videoId={video_id}&text=true",
            headers={"x-api-key": supadata_key},
            timeout=15,
        )
        if res.status_code == 200:
            return res.json().get("content", "").strip()
    except Exception:
        pass
    return ""


@st.cache_resource(show_spinner=False)
def create_retriever(cache_key: str, video_id: str | None, manual_text: str = ""):
    transcript = manual_text.strip()

    # 1. Try Supadata API (bypasses Streamlit Cloud IP blocking)
    if not transcript and video_id:
        transcript = fetch_transcript_from_supadata(video_id)

    # 2. Fallback to youtube-transcript-api (works locally & on unblocked IPs)
    if not transcript and video_id:
        api = YouTubeTranscriptApi()
        try:
            transcript_list = api.fetch(video_id, languages=["hi", "en", "en-IN", "en-US", "hi-IN"])
        except NoTranscriptFound:
            transcript_list = api.list(video_id).find_transcript(["hi", "en", "en-IN", "en-US", "hi-IN"]).fetch()
        transcript = " ".join(chunk.text for chunk in transcript_list).strip()

    if not transcript:
        raise ValueError("Transcript is empty or unavailable.")

    chunks = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200).create_documents([transcript])
    vector_store = FAISS.from_documents(chunks, get_local_embeddings())
    return vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 8, "fetch_k": 20})


def get_free_llm_pool():
    pool = []
    if os.getenv("GOOGLE_API_KEY"):
        for model in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-flash-lite"]:
            pool.append(ChatGoogleGenerativeAI(model=model, max_retries=1))
    if os.getenv("GROQ_API_KEY"):
        for model in ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "qwen/qwen3-32b", "gemma2-9b-it"]:
            pool.append(ChatGroq(model=model, max_retries=1))
    if os.getenv("OPENROUTER_API_KEY"):
        for model in [
            "meta-llama/llama-3.3-70b-instruct:free",
            "google/gemma-3-27b-it:free",
            "qwen/qwen-2.5-72b-instruct:free",
            "mistralai/mistral-small-3.1-24b-instruct:free",
        ]:
            pool.append(
                ChatOpenAI(
                    model=model,
                    base_url="https://openrouter.ai/api/v1",
                    api_key=os.getenv("OPENROUTER_API_KEY"),
                    max_retries=1,
                )
            )
    return pool


def extract_video_id(text: str) -> str | None:
    if not text:
        return None
    cleaned = text.strip()
    if re.match(r"^[0-9A-Za-z_-]{11}$", cleaned):
        return cleaned
    m = re.search(r"(?:v=|/|be/)([0-9A-Za-z_-]{11})", cleaned)
    return m.group(1) if m else None


def render_answer_card(question_text: str, answer_text: str) -> str:
    formatted_html = answer_text.replace("\n", "<br>")
    return f"""
    <div class="answer-card">
        <div class="answer-question">Q: {question_text}</div>
        <div class="answer-body">{formatted_html}</div>
    </div>
    """


# ==========================================
# 3. SESSION STATE
# ==========================================
st.session_state.setdefault("active_source", None)
st.session_state.setdefault("qa_history", [])
st.session_state.setdefault("preset_q", "")


# ==========================================
# 4. TOP NAVIGATION BAR
# ==========================================
st.markdown(
    """
    <div class="pro-navbar">
        <div class="brand-wrap">
            <div class="brand-logo-text">IQ</div>
            <div>
                <div class="brand-title">Transcript<span>IQ</span></div>
                <div class="brand-sub">Obsidian Edition · Bilingual Video Intelligence & Grounded Q&A</div>
            </div>
        </div>
        <div class="nav-pills">
            <span class="nav-pill nav-pill-live"><span class="live-dot"></span>EN · HI Active</span>
            <span class="nav-pill">Cloud + Fallback RAG</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 5. MAIN SPLIT WORKSPACE
# ==========================================
left_col, right_col = st.columns([1, 1.2], gap="large")

with left_col:
    with st.container(border=True):
        st.markdown(
            '<div class="panel-header"><span class="panel-title">Video & Transcript Source</span><span class="panel-step">Step 01</span></div>',
            unsafe_allow_html=True,
        )
        video_input = st.text_input(
            "YouTube URL or Video ID",
            placeholder="https://youtu.be/g5syhBPU4Aw or g5syhBPU4Aw",
        )
        video_id = extract_video_id(video_input)

        if video_id:
            st.video(f"https://www.youtube.com/watch?v={video_id}")
            mode_label = "Supadata Cloud API" if os.getenv("SUPADATA_API_KEY") else "Direct Transcript Fetch"
            st.markdown(
                f"""
                <div class="video-meta-bar">
                    <span>Source ID: <strong>{video_id}</strong></span>
                    <span>Mode: <strong>{mode_label}</strong></span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif video_input:
            st.warning("Please enter a valid YouTube URL or 11-character video ID.")
        else:
            st.markdown(
                """
                <div class="empty-dropzone">
                    <strong>No Media Loaded</strong>
                    Paste any YouTube link above, or expand the manual transcript box below if cloud IP is blocked.
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Fallback: Paste Transcript Manually (Cloud IP Block Bypass)", expanded=False):
            manual_transcript = st.text_area(
                "Raw Transcript Text",
                height=130,
                placeholder="If YouTube blocks cloud server IPs, copy the transcript from YouTube and paste it here...",
            )

        source_signature = (
            f"manual:{hashlib.md5(manual_transcript.strip().encode()).hexdigest()}"
            if manual_transcript.strip()
            else f"yt:{video_id}"
        )

        if source_signature != st.session_state.active_source:
            st.session_state.active_source = source_signature
            st.session_state.qa_history = []
            st.session_state.preset_q = ""

with right_col:
    with st.container(border=True):
        st.markdown(
            '<div class="panel-header"><span class="panel-title">Transcript Analysis</span><span class="panel-step">Step 02</span></div>',
            unsafe_allow_html=True,
        )

        has_source = bool(video_id or manual_transcript.strip())

        if has_source:
            p1, p2, p3 = st.columns(3)
            with p1:
                if st.button("Summary", type="secondary"):
                    st.session_state.preset_q = "Give a concise summary of what is discussed in this video."
            with p2:
                if st.button("Key Takeaways", type="secondary"):
                    st.session_state.preset_q = "What are the main points and key takeaways discussed in this video?"
            with p3:
                if st.button("Hindi Summary", type="secondary"):
                    st.session_state.preset_q = "इस वीडियो का मुख्य सारांश हिंदी में बताएं।"

        question = st.text_input(
            "Ask a Question (English or Hindi)",
            value=st.session_state.preset_q,
            placeholder="e.g., What are the main strategies discussed in this video?",
        )

        if st.session_state.qa_history:
            action_col1, action_col2 = st.columns([3, 1])
            with action_col1:
                submit_clicked = st.button("Generate Response", type="primary")
            with action_col2:
                if st.button("Clear", type="secondary"):
                    st.session_state.qa_history = []
                    st.session_state.preset_q = ""
                    st.rerun()
        else:
            submit_clicked = st.button("Generate Response", type="primary")

        if submit_clicked:
            st.session_state.preset_q = ""
            if not has_source or not question.strip():
                st.warning("Please provide a YouTube link (or paste a transcript) along with your question.")
            else:
                llm_pool = get_free_llm_pool()
                if not llm_pool:
                    st.error("Add at least one API key (`GOOGLE_API_KEY`, `GROQ_API_KEY`, or `OPENROUTER_API_KEY`) in `.env` or Streamlit Secrets.")
                    st.stop()

                status_box = st.empty()
                status_box.markdown(
                    '<div class="status-bar"><span class="status-dot"></span>Indexing transcript & building vector store...</div>',
                    unsafe_allow_html=True,
                )

                try:
                    retriever = create_retriever(source_signature, video_id, manual_transcript)
                except TranscriptsDisabled:
                    status_box.empty()
                    st.error("Captions are disabled for this video. Please paste the transcript manually in Step 01.")
                    st.stop()
                except NoTranscriptFound:
                    status_box.empty()
                    st.error("No English or Hindi captions were found. Try pasting the transcript manually in Step 01.")
                    st.stop()
                except VideoUnavailable:
                    status_box.empty()
                    st.error("This video is unavailable or private.")
                    st.stop()
                except Exception as e:
                    status_box.empty()
                    err_msg = str(e)
                    if "blocked" in err_msg.lower() or "ip" in err_msg.lower():
                        st.error(
                            "YouTube blocked this cloud server's IP address. Add `SUPADATA_API_KEY` in Secrets OR expand **Fallback: Paste Transcript Manually** in Step 01."
                        )
                    else:
                        st.error(f"Transcript error: {err_msg}")
                    st.stop()

                status_box.markdown(
                    '<div class="status-bar"><span class="status-dot"></span>Synthesizing grounded response...</div>',
                    unsafe_allow_html=True,
                )

                prompt = PromptTemplate(
                    template="""You are a helpful bilingual video analyst fluent in English and Hindi.
Using ONLY the transcript excerpts provided below, answer the user's question clearly and concisely (around 60–90 words).
- If the user asks for a summary or key takeaways, synthesize the main points covered in the provided transcript excerpts.
- Reply in the SAME language as the user's question (English if asked in English, Hindi/Hinglish if asked in Hindi/Hinglish).
- Only say "I don't know." if the transcript excerpts are completely unrelated to the question.

Transcript Excerpts:
{context}

Question: {question}""",
                    input_variables=["context", "question"],
                )

                full_answer = ""
                last_error = None

                for llm in llm_pool:
                    try:
                        chain = (
                            RunnableParallel(
                                {
                                    "context": retriever | RunnableLambda(lambda docs: "\n\n".join(d.page_content for d in docs)),
                                    "question": RunnablePassthrough(),
                                }
                            )
                            | prompt
                            | llm
                            | StrOutputParser()
                        )

                        for chunk in chain.stream(question):
                            if chunk:
                                full_answer += chunk
                                status_box.markdown(
                                    render_answer_card(question, full_answer),
                                    unsafe_allow_html=True,
                                )
                        if full_answer.strip():
                            break
                    except Exception as e:
                        last_error = e
                        full_answer = ""

                if full_answer.strip():
                    status_box.empty()
                    st.session_state.qa_history.insert(
                        0, {"question": question.strip(), "answer": full_answer.strip()}
                    )
                else:
                    status_box.empty()
                    st.error(f"All available models hit rate limits or failed: {last_error}")

        for item in st.session_state.qa_history:
            st.markdown(
                render_answer_card(item["question"], item["answer"]),
                unsafe_allow_html=True,
            )