import os
import re
import requests
import streamlit as st
from dotenv import load_dotenv

# --- Core RAG Imports ---
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ==========================================
# 1. PAGE SETUP & CLEAN WHITE THEME
# ==========================================
st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="🎥", layout="wide")

st.markdown(
    """
    <style>
        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff !important;
            border: 1px solid #e2e8f0 !important;
            border-radius: 14px !important;
            padding: 1.5rem !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04) !important;
        }
        div.stButton > button[kind="primary"] {
            background-color: #2563eb !important;
            color: #ffffff !important;
            border-radius: 8px !important;
            border: none !important;
            font-weight: 600 !important;
            width: 100%;
        }
        .answer-box {
            background-color: #eff6ff;
            border-left: 4px solid #2563eb;
            padding: 1rem 1.25rem;
            border-radius: 8px;
            color: #1e293b;
            font-size: 1rem;
            line-height: 1.6;
            margin-top: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 2. HELPER FUNCTIONS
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

        raise RuntimeError(f"Supadata could not fetch transcript ({last_err}). Use Manual Paste on the left.")

    # 2. Local YouTubeTranscriptApi fallback
    transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=["en", "hi"])
    return " ".join(chunk.text for chunk in transcript_list)


def get_active_groq_llm(groq_api_key: str):
    """Automatically picks available chat models from your Groq account (never hits 404)."""
    preferred_models = [
        "llama-3.1-8b-instant",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "qwen/qwen3-32b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ]
    available_ids = []
    try:
        res = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {groq_api_key}"},
            timeout=10,
        )
        if res.status_code == 200:
            all_ids = [m["id"] for m in res.json().get("data", [])]
            # Filter out audio/whisper/guard/embedding models
            chat_ids = [
                mid for mid in all_ids
                if not any(x in mid.lower() for x in ["whisper", "guard", "tts", "embed", "orpheus"])
            ]
            # Order preferred models first, followed by any other live chat models
            available_ids = [m for m in preferred_models if m in chat_ids] + [
                m for m in chat_ids if m not in preferred_models
            ]
    except Exception:
        pass

    if not available_ids:
        available_ids = preferred_models

    llm = ChatGroq(model=available_ids[0], api_key=groq_api_key)
    if len(available_ids) > 1:
        llm = llm.with_fallbacks(
            [ChatGroq(model=m, api_key=groq_api_key) for m in available_ids[1:4]]
        )
    return llm


def format_doc(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


@st.cache_resource(show_spinner=False)
def build_rag_chain(video_id: str, manual_text: str, groq_api_key: str):
    """Core RAG Pipeline: Transcript -> Split -> Embed -> FAISS -> Parallel Chain."""
    # Step 1: Load Transcript
    transcript = manual_text.strip() if manual_text.strip() else get_video_transcript(video_id)

    # Step 2: Split into Chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])

    # Step 3: Create Embeddings & FAISS Vector Store
    vector_store = FAISS.from_documents(chunks, get_embeddings())
    retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 6, "fetch_k": 15})

    # Step 4: Setup Active Groq LLM with Fallbacks
    llm = get_active_groq_llm(groq_api_key)

    # Step 5: Prompt Template
    prompt = PromptTemplate(
        template="""You are a helpful assistant.
Answer ONLY from the provided transcript context, and give your answer clearly within 60-80 words.
If the context is insufficient, just say you don't know.
Reply in the same language as the user's question (English or Hindi).

{context}
Question: {question}""",
        input_variables=["context", "question"],
    )

    # Step 6: Parallel Chain & Output Parser
    parallel_chain = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_doc),
            "question": RunnablePassthrough(),
        }
    )
    parser = StrOutputParser()
    chain = parallel_chain | prompt | llm | parser
    return chain


# ==========================================
# 3. USER INTERFACE (WHITE THEME)
# ==========================================
st.title("🎥 YouTube Video RAG Chatbot")
st.caption("Ask questions or generate summaries from any YouTube video using Groq & FAISS.")

left_col, right_col = st.columns([1, 1.2], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("1. Enter YouTube Video")
        video_input = st.text_input(
            "YouTube Link or Video ID",
            placeholder="e.g., https://youtu.be/q7nG6rCxbK4 or q7nG6rCxbK4",
        )
        video_id = extract_video_id(video_input)

        if video_id:
            st.video(f"https://www.youtube.com/watch?v={video_id}")

        with st.expander("Optional: Paste Transcript Manually (Backup)"):
            manual_transcript = st.text_area(
                "Paste transcript here if captions are disabled:",
                height=120,
            )

with right_col:
    with st.container(border=True):
        st.subheader("2. Ask Anything About the Video")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Give 3 Main Points"):
                st.session_state["user_question"] = "Give me 3 main points from this video"
        with col2:
            if st.button("Summarize Video"):
                st.session_state["user_question"] = "Can you summarize this video?"

        question = st.text_input(
            "Your Question",
            value=st.session_state.get("user_question", ""),
            placeholder="e.g., What is the main message of this video?",
        )

        if st.button("Get Answer", type="primary"):
            groq_key = get_api_key("GROQ_API_KEY")

            if not groq_key:
                st.error("Please add `GROQ_API_KEY` in your `.env` file or Streamlit Secrets.")
            elif not video_id and not manual_transcript.strip():
                st.warning("Please enter a valid YouTube link/ID or paste a transcript.")
            elif not question.strip():
                st.warning("Please type a question first.")
            else:
                try:
                    with st.spinner("Reading transcript and generating answer..."):
                        chain = build_rag_chain(video_id, manual_transcript, groq_key)
                        answer = chain.invoke(question)

                    st.markdown(
                        f'<div class="answer-box"><strong>Answer:</strong><br>{answer}</div>',
                        unsafe_allow_html=True,
                    )
                except TranscriptsDisabled:
                    st.error("No captions detected for this video!")
                except Exception as e:
                    st.error(f"Error: {e}")