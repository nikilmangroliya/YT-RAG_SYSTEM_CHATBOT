import os
import re
import html
import requests
import streamlit as st
from dotenv import load_dotenv

# --- Core RAG Imports ---
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ==========================================
# 1. PAGE SETUP & POPPINS WHITE THEME
# ==========================================
st.set_page_config(
    page_title="VidSense AI — Video Intelligence Platform",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp, button, input, textarea {
            font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }

        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }

        header[data-testid="stHeader"] {
            background: transparent;
        }

        .block-container {
            max-width: 1160px;
            padding-top: 2rem;
            padding-bottom: 3.5rem;
        }

        /* Clean Header: Name Only in Poppins */
        .hero-header {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 1.45rem 1.85rem;
            margin-bottom: 1.65rem;
            box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
        }
        .hero-title {
            font-family: 'Poppins', sans-serif !important;
            font-size: 1.6rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0;
            letter-spacing: -0.025em;
            line-height: 1.2;
        }
        .hero-title span {
            color: #2563eb;
        }
        .hero-subtitle {
            font-family: 'Poppins', sans-serif !important;
            font-size: 0.85rem;
            font-weight: 400;
            color: #64748b;
            margin: 0.28rem 0 0 0;
            line-height: 1.4;
        }

        /* White Cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff !important;
            border: 1px solid #e2e8f0 !important;
            border-radius: 16px !important;
            padding: 1.5rem 1.65rem !important;
            box-shadow: 0 6px 24px rgba(15, 23, 42, 0.04) !important;
        }

        .section-heading {
            font-size: 1.02rem;
            font-weight: 600;
            color: #0f172a;
            margin-bottom: 0.2rem;
            letter-spacing: -0.01em;
        }
        .section-caption {
            font-size: 0.8rem;
            font-weight: 400;
            color: #64748b;
            margin-bottom: 1.1rem;
            padding-bottom: 0.75rem;
            border-bottom: 1px solid #f1f5f9;
        }

        /* Hide "Press Enter to apply" text */
        div[data-testid="InputInstructions"] {
            display: none !important;
        }

        /* Overlap-Proof Input Fields */
        div[data-testid="stTextInput"] label,
        div[data-testid="stTextArea"] label {
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            color: #334155 !important;
            letter-spacing: 0.01em;
        }
        div[data-testid="stTextInput"] div[data-baseweb="input"] {
            background-color: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 10px !important;
            padding-right: 0.35rem !important;
            overflow: hidden !important;
        }
        div[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within {
            border-color: #2563eb !important;
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
        }
        div[data-testid="stTextInput"] input {
            background-color: #ffffff !important;
            border: none !important;
            box-shadow: none !important;
            color: #0f172a !important;
            font-size: 0.88rem !important;
            padding: 0.62rem 2.25rem 0.62rem 0.85rem !important;
            text-overflow: ellipsis !important;
            white-space: nowrap !important;
            overflow: hidden !important;
        }
        div[data-testid="stTextInput"] input::placeholder {
            color: #94a3b8 !important;
            font-size: 0.84rem !important;
            opacity: 1 !important;
        }
        div[data-testid="stTextInput"] input:focus::placeholder,
        div[data-testid="stTextInput"] input:not(:placeholder-shown)::placeholder {
            opacity: 0 !important;
            color: transparent !important;
        }

        div[data-testid="stTextArea"] textarea {
            background-color: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 10px !important;
            color: #0f172a !important;
            font-size: 0.88rem !important;
            padding: 0.65rem 0.9rem !important;
        }
        div[data-testid="stTextArea"] textarea:focus {
            border-color: #2563eb !important;
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
        }
        div[data-testid="stTextArea"] textarea:focus::placeholder,
        div[data-testid="stTextArea"] textarea:not(:placeholder-shown)::placeholder {
            opacity: 0 !important;
        }

        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
            color: #ffffff !important;
            border-radius: 10px !important;
            border: none !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            padding: 0.65rem 1.2rem !important;
            width: 100%;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.24);
            transition: all 0.15s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(37, 99, 235, 0.32);
        }

        div.stButton > button[kind="secondary"] {
            background-color: #f8fafc !important;
            color: #334155 !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 9px !important;
            font-size: 0.79rem !important;
            font-weight: 500 !important;
            padding: 0.45rem 0.65rem !important;
            width: 100%;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: #2563eb !important;
            color: #2563eb !important;
            background-color: #eff6ff !important;
        }

        iframe {
            border-radius: 12px !important;
            border: 1px solid #e2e8f0 !important;
        }
        .answer-box {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-left: 4px solid #2563eb;
            padding: 1.2rem 1.35rem;
            border-radius: 12px;
            color: #1e293b;
            font-size: 0.93rem;
            font-weight: 400;
            line-height: 1.72;
            margin-top: 1.15rem;
        }
        .answer-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #2563eb;
            margin-bottom: 0.45rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 2. HELPER FUNCTIONS (CORE UNCHANGED)
# ==========================================
def get_api_key(key_name: str) -> str:
    """Reads API key from .env (local) or Streamlit Secrets (cloud)."""
    if os.getenv(key_name):
        return os.getenv(key_name).strip()
    try:
        if key_name in st.secrets:
            return str(st.secrets[key_name]).strip()
    except Exception:
        pass
    return ""


def extract_video_id(url_or_id: str) -> str:
    """Extracts 11-character YouTube Video ID from a link or ID."""
    text = url_or_id.strip()
    if re.match(r"^[0-9A-Za-z_-]{11}$", text):
        return text
    match = re.search(r"(?:v=|/|be/)([0-9A-Za-z_-]{11})", text)
    return match.group(1) if match else ""


def get_video_transcript(video_id: str) -> str:
    """Fetches transcript using Supadata API (for cloud) or YouTubeTranscriptApi (for local)."""
    supadata_key = get_api_key("SUPADATA_API_KEY")

    # 1. Supadata Cloud API (Bypasses Streamlit Cloud IP block)
    if supadata_key:
        headers = {"x-api-key": supadata_key}
        endpoints = [
            ("https://api.supadata.ai/v1/youtube/transcript", {"videoId": video_id, "text": "true"}),
            ("https://api.supadata.ai/v1/transcript", {"url": f"https://www.youtube.com/watch?v={video_id}", "text": "true"}),
        ]
        last_err = ""
        for url, params in endpoints:
            res = requests.get(url, params=params, headers=headers, timeout=25)
            if res.status_code == 200:
                content = res.json().get("content", "")
                if isinstance(content, str) and content.strip():
                    return content.strip()
                if isinstance(content, list):
                    joined = " ".join(c.get("text", "") for c in content if isinstance(c, dict)).strip()
                    if joined:
                        return joined
            else:
                last_err = f"Status {res.status_code}: {res.text}"

        raise RuntimeError(f"Unable to retrieve transcript via Supadata ({last_err}). Please use the manual transcript option on the left.")

    # 2. Local YouTubeTranscriptApi fallback
    transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=["en", "hi"])
    return " ".join(chunk.text for chunk in transcript_list)


def get_primary_gemini_llm(google_api_key: str, groq_api_key: str):
    """Uses Google Gemini as primary LLM, with active Groq models as automatic backup."""
    llm_candidates = []

    # 1. Primary: Google Gemini Models (accepts AQ.Ab8... and AIza... keys)
    if google_api_key:
        gemini_models = [
            "gemini-3.5-flash-lite",
            "gemini-3.8-flash",
            "gemini-helium",
        ]
        for model_name in gemini_models:
            llm_candidates.append(
                ChatGoogleGenerativeAI(model=model_name, google_api_key=google_api_key)
            )

    # 2. Backup: Active Groq Models (if Gemini hits quota or fails)
    if groq_api_key:
        preferred_groq = [
            "llama-3.1-8b-instant",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "qwen/qwen3-32b",
        ]
        try:
            res = requests.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {groq_api_key}"},
                timeout=10,
            )
            if res.status_code == 200:
                all_ids = [m["id"] for m in res.json().get("data", [])]
                chat_ids = [
                    mid for mid in all_ids
                    if not any(x in mid.lower() for x in ["whisper", "guard", "tts", "embed", "orpheus"])
                ]
                ordered_groq = [m for m in preferred_groq if m in chat_ids] + [
                    m for m in chat_ids if m not in preferred_groq
                ]
                for g_model in ordered_groq[:3]:
                    llm_candidates.append(ChatGroq(model=g_model, api_key=groq_api_key))
        except Exception:
            llm_candidates.append(ChatGroq(model="llama-3.1-8b-instant", api_key=groq_api_key))

    if not llm_candidates:
        raise ValueError("No API key found. Please add `GOOGLE_API_KEY` or `GROQ_API_KEY` in Secrets or `.env`.")

    primary_llm = llm_candidates[0]
    if len(llm_candidates) > 1:
        primary_llm = primary_llm.with_fallbacks(llm_candidates[1:])
    return primary_llm


def format_doc(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


@st.cache_resource(show_spinner=False)
def build_rag_chain(video_id: str, manual_text: str, google_api_key: str, groq_api_key: str):
    """Core RAG Pipeline: Transcript -> Split -> Embed -> FAISS -> Gemini Chain."""
    transcript = manual_text.strip() if manual_text.strip() else get_video_transcript(video_id)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])

    vector_store = FAISS.from_documents(chunks, get_embeddings())
    retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 8, "fetch_k": 20})

    llm = get_primary_gemini_llm(google_api_key, groq_api_key)

    prompt = PromptTemplate(
        template="""You are a professional bilingual video analyst fluent in English and Hindi.
Answer ONLY using the provided transcript context, keeping your response clear, well-structured, and concise (around 70–100 words).
If the context does not contain enough information, politely state that the transcript does not cover this topic.
Respond in the exact same language as the user's question (English or Hindi).

{context}
Question: {question}""",
        input_variables=["context", "question"],
    )

    parallel_chain = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_doc),
            "question": RunnablePassthrough(),
        }
    )
    parser = StrOutputParser()
    return parallel_chain | prompt | llm | parser


# ==========================================
# 3. USER INTERFACE (POPPINS WHITE THEME)
# ==========================================
st.markdown(
    """
    <div class="hero-header">
        <h1 class="hero-title">VidSense <span>AI</span></h1>
        <p class="hero-subtitle">AI-Powered Video Intelligence &amp; Grounded Bilingual Q&amp;A</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left_col, right_col = st.columns([1, 1.2], gap="large")

with left_col:
    with st.container(border=True):
        st.markdown('<div class="section-heading">1. Source Configuration</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Enter a YouTube video URL or 11-character identifier to load transcript data.</div>', unsafe_allow_html=True)

        video_input = st.text_input(
            "YouTube Video URL or ID",
            placeholder="Enter YouTube link or video ID...",
        )
        video_id = extract_video_id(video_input)

        if video_id:
            st.video(f"https://www.youtube.com/watch?v={video_id}")

        with st.expander("Manual Transcript Input (Optional Fallback)"):
            manual_transcript = st.text_area(
                "Transcript Text",
                height=120,
                placeholder="Paste complete transcript text if automated extraction is unavailable...",
            )

with right_col:
    with st.container(border=True):
        st.markdown('<div class="section-heading">2. Analytical Workspace</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Select an automated synthesis preset or submit a custom inquiry in English or Hindi.</div>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("Key Insights", type="secondary"):
                st.session_state["user_question"] = "Identify and summarize the 3 most critical insights presented in this video."
        with col2:
            if st.button("Executive Summary", type="secondary"):
                st.session_state["user_question"] = "Provide a concise, structured executive summary of this video."
        with col3:
            if st.button("Hindi Overview", type="secondary"):
                st.session_state["user_question"] = "इस वीडियो का मुख्य सारांश स्पष्ट और संक्षिप्त हिंदी में प्रस्तुत करें।"

        question = st.text_input(
            "Inquiry",
            value=st.session_state.get("user_question", ""),
            placeholder="Enter your analytical question...",
        )

        if st.button("Synthesize Response", type="primary"):
            google_key = get_api_key("GOOGLE_API_KEY")
            groq_key = get_api_key("GROQ_API_KEY")

            if not (google_key or groq_key):
                st.error("Configuration Error: Please add `GOOGLE_API_KEY` or `GROQ_API_KEY` in Streamlit Secrets or `.env`.")
            elif not video_id and not manual_transcript.strip():
                st.warning("Source Required: Please provide a valid YouTube link/ID or paste a transcript.")
            elif not question.strip():
                st.warning("Inquiry Required: Please enter a question or select an analytical preset.")
            else:
                try:
                    with st.spinner("Indexing transcript and synthesizing grounded response..."):
                        chain = build_rag_chain(video_id, manual_transcript, google_key, groq_key)
                        answer = chain.invoke(question)

                    safe_answer = html.escape(answer).replace("\n", "<br>")
                    st.markdown(
                        f"""
                        <div class="answer-box">
                            <div class="answer-label">Synthesized Insight</div>
                            <div>{safe_answer}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                except TranscriptsDisabled:
                    st.error("Transcript Unavailable: Captions are disabled for this video.")
                except Exception as e:
                    st.error(f"Processing Error: {e}")