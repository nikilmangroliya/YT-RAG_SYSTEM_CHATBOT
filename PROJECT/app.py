import os
import re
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
# 1. PAGE CONFIG & DESIGN SYSTEM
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
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        :root {
            --glass-bg: rgba(255, 255, 255, 0.78);
            --glass-border: rgba(226, 232, 240, 0.95);
            --text-primary: #0f172a;
            --text-secondary: #475569;
            --text-muted: #64748b;
            --accent-primary: #0d9488;
            --accent-dark: #0f766e;
            --accent-soft: rgba(13, 148, 136, 0.1);
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--text-primary);
        }

        .stApp {
            background:
                radial-gradient(circle at 12% 14%, rgba(13, 148, 136, 0.13), transparent 40%),
                radial-gradient(circle at 88% 18%, rgba(59, 130, 246, 0.12), transparent 42%),
                radial-gradient(circle at 50% 92%, rgba(148, 163, 184, 0.18), transparent 50%),
                #f1f5f9;
        }

        header[data-testid="stHeader"] {
            background: transparent;
        }

        .block-container {
            max-width: 1180px;
            padding-top: 2.25rem;
            padding-bottom: 4rem;
        }

        /* Executive Header with Typographic Logo */
        .pro-navbar {
            background: rgba(255, 255, 255, 0.85);
            backdrop-filter: blur(24px);
            border: 1px solid var(--glass-border);
            border-radius: 18px;
            padding: 1.35rem 1.85rem;
            margin-bottom: 1.75rem;
            box-shadow: 0 8px 30px rgba(15, 23, 42, 0.04);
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
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #0d9488 100%);
            color: #ffffff;
            display: flex;
            align-items: center;
            justify-content: center;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 800;
            font-size: 1.15rem;
            letter-spacing: -0.04em;
            box-shadow: 0 6px 16px rgba(15, 23, 42, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.15);
            user-select: none;
        }
        .brand-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.45rem;
            font-weight: 800;
            color: var(--text-primary);
            margin: 0;
            letter-spacing: -0.03em;
            line-height: 1.15;
        }
        .brand-title span {
            color: var(--accent-primary);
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
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            color: #475569;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.38rem 0.8rem;
            border-radius: 8px;
        }
        .nav-pill-live {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            color: var(--accent-dark);
            background: #f0fdfa;
            border-color: #99f6e4;
        }
        .live-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: #10b981;
            box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.18);
        }

        /* Equal-Height Glassmorphic Cards with Proper Inner & Bottom Padding */
        div[data-testid="stHorizontalBlock"] {
            align-items: stretch !important;
        }
        div[data-testid="stColumn"] > div {
            height: 100%;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--glass-bg) !important;
            backdrop-filter: blur(24px) !important;
            border: 1px solid var(--glass-border) !important;
            border-radius: 18px !important;
            box-shadow: 0 12px 36px rgba(15, 23, 42, 0.05) !important;
            padding: 1.5rem 1.65rem 2rem 1.65rem !important;
            height: 100% !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] > div {
            padding-bottom: 0.65rem !important;
        }

        .panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 0.8rem;
            margin-bottom: 1.15rem;
            border-bottom: 1px solid #e2e8f0;
        }
        .panel-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.01em;
        }
        .panel-step {
            font-size: 0.72rem;
            font-weight: 700;
            color: var(--accent-primary);
            background: var(--accent-soft);
            padding: 0.2rem 0.55rem;
            border-radius: 6px;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }

        /* Inputs */
        div[data-testid="stTextInput"] {
            margin-bottom: 0.85rem !important;
        }
        div[data-testid="stTextInput"] label {
            color: var(--text-secondary) !important;
            font-size: 0.76rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.4rem !important;
        }
        div[data-testid="stTextInput"] input {
            background: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 10px !important;
            color: var(--text-primary) !important;
            font-size: 0.93rem !important;
            padding: 0.7rem 0.95rem !important;
            transition: all 0.15s ease;
        }
        div[data-testid="stTextInput"] input:focus {
            border-color: var(--accent-primary) !important;
            box-shadow: 0 0 0 3px rgba(13, 148, 136, 0.16) !important;
        }

        /* Buttons */
        div.stButton {
            margin-top: 0.35rem !important;
            margin-bottom: 0.5rem !important;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #0d9488 0%, #0f766e 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
            padding: 0.68rem 1.35rem !important;
            width: 100%;
            box-shadow: 0 6px 16px rgba(13, 148, 136, 0.25);
            transition: all 0.15s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 22px rgba(13, 148, 136, 0.34);
        }

        div.stButton > button[kind="secondary"] {
            background: #ffffff !important;
            color: #334155 !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 9px !important;
            font-size: 0.8rem !important;
            font-weight: 500 !important;
            padding: 0.45rem 0.6rem !important;
            width: 100%;
            white-space: nowrap !important;
            transition: all 0.15s ease;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: var(--accent-primary) !important;
            color: var(--accent-dark) !important;
            background: #f0fdfa !important;
        }

        /* Video Player & Metadata Bar Spacing */
        div[data-testid="stVideo"] {
            margin-top: 0.35rem !important;
            margin-bottom: 0.35rem !important;
        }
        iframe {
            border-radius: 12px !important;
            border: 1px solid #e2e8f0 !important;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.07);
        }
        .video-meta-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-top: 0.85rem;
            margin-bottom: 0.75rem;
            padding: 0.75rem 1rem;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            font-size: 0.82rem;
            color: var(--text-secondary);
        }
        .empty-dropzone {
            background: rgba(248, 250, 252, 0.85);
            border: 1.5px dashed #cbd5e1;
            border-radius: 12px;
            padding: 2rem 1.35rem;
            text-align: center;
            color: var(--text-secondary);
            font-size: 0.88rem;
            margin-top: 0.4rem;
            margin-bottom: 0.6rem;
        }
        .empty-dropzone strong {
            display: block;
            color: var(--text-primary);
            font-size: 0.96rem;
            margin-bottom: 0.3rem;
        }

        /* Status Bar */
        .status-bar {
            background: #f0fdfa;
            border: 1px solid #99f6e4;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin: 1rem 0 0.75rem 0;
            color: var(--accent-dark);
            font-size: 0.88rem;
            font-weight: 500;
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }
        .status-dot {
            height: 8px;
            width: 8px;
            background-color: var(--accent-primary);
            border-radius: 50%;
            display: inline-block;
            animation: pulseDot 1.4s infinite ease-in-out;
        }
        @keyframes pulseDot {
            0%, 100% { opacity: 0.35; transform: scale(0.9); }
            50% { opacity: 1; transform: scale(1.15); }
        }

        /* Response Card */
        .answer-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 4px solid var(--accent-primary);
            border-radius: 12px;
            padding: 1.3rem 1.45rem;
            margin: 1rem 0 0.85rem 0;
            box-shadow: 0 6px 22px rgba(15, 23, 42, 0.05);
        }
        .answer-question {
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--text-muted);
            margin-bottom: 0.6rem;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid #f1f5f9;
        }
        .answer-body {
            color: var(--text-primary);
            font-size: 0.96rem;
            line-height: 1.7;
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


@st.cache_resource(show_spinner=False)
def create_retriever(video_id: str):
    api = YouTubeTranscriptApi()
    try:
        transcript_list = api.fetch(video_id, languages=["hi", "en", "en-IN", "en-US", "hi-IN"])
    except NoTranscriptFound:
        transcript_list = api.list(video_id).find_transcript(["hi", "en", "en-IN", "en-US", "hi-IN"]).fetch()

    transcript = " ".join(chunk.text for chunk in transcript_list).strip()
    if not transcript:
        raise ValueError("Transcript is empty for this video.")

    chunks = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200).create_documents([transcript])
    vector_store = FAISS.from_documents(chunks, get_local_embeddings())
    # MMR search pulls diverse segments across the video so summary & takeaway queries succeed
    return vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 8, "fetch_k": 20})


def get_free_llm_pool():
    pool = []
    if os.getenv("GOOGLE_API_KEY"):
        for model in ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen", "gemini-helium"]:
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
st.session_state.setdefault("active_video", None)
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
                <div class="brand-sub">Bilingual Video Intelligence & Grounded Q&A Workspace</div>
            </div>
        </div>
        <div class="nav-pills">
            <span class="nav-pill nav-pill-live"><span class="live-dot"></span>EN · HI Ready</span>
            <span class="nav-pill">Multi-Model RAG</span>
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
            '<div class="panel-header"><span class="panel-title">Video Source</span><span class="panel-step">Step 01</span></div>',
            unsafe_allow_html=True,
        )
        video_input = st.text_input(
            "YouTube URL or Video ID",
            placeholder="https://youtu.be/g5syhBPU4Aw or g5syhBPU4Aw",
        )
        video_id = extract_video_id(video_input)

        if video_id != st.session_state.active_video:
            st.session_state.active_video = video_id
            st.session_state.qa_history = []
            st.session_state.preset_q = ""

        if video_id:
            st.video(f"https://www.youtube.com/watch?v={video_id}")
            st.markdown(
                f"""
                <div class="video-meta-bar">
                    <span>Source ID: <strong>{video_id}</strong></span>
                    <span>Captions: <strong>English & Hindi</strong></span>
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
                    Paste any YouTube link or 11-character video ID above to initialize the workspace.
                </div>
                """,
                unsafe_allow_html=True,
            )

with right_col:
    with st.container(border=True):
        st.markdown(
            '<div class="panel-header"><span class="panel-title">Transcript Analysis</span><span class="panel-step">Step 02</span></div>',
            unsafe_allow_html=True,
        )

        if video_id:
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
            if not video_id or not question.strip():
                st.warning("Please provide both a valid YouTube source and a question.")
            else:
                llm_pool = get_free_llm_pool()
                if not llm_pool:
                    st.error("Add at least one API key (`GOOGLE_API_KEY`, `GROQ_API_KEY`, or `OPENROUTER_API_KEY`) in `.env`.")
                    st.stop()

                status_box = st.empty()
                status_box.markdown(
                    '<div class="status-bar"><span class="status-dot"></span>Indexing video transcript...</div>',
                    unsafe_allow_html=True,
                )

                try:
                    retriever = create_retriever(video_id)
                except TranscriptsDisabled:
                    status_box.empty()
                    st.error("Captions are disabled for this video.")
                    st.stop()
                except NoTranscriptFound:
                    status_box.empty()
                    st.error("No English or Hindi captions were found for this video.")
                    st.stop()
                except VideoUnavailable:
                    status_box.empty()
                    st.error("This video is unavailable or private.")
                    st.stop()
                except Exception as e:
                    status_box.empty()
                    st.error(f"Transcript error: {e}")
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