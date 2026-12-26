import os
import re
import requests
import streamlit as st
from dotenv import load_dotenv

# --- Core RAG Imports ---
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

# Load API keys from .env file
load_dotenv()

# ==========================================
# 1. PAGE SETUP & CLEAN WHITE THEME
# ==========================================
st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="🎥", layout="wide")

st.markdown(
    """
    <style>
        /* Clean White Background */
        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }
        /* White Card Container */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff !important;
            border: 1px solid #e2e8f0 !important;
            border-radius: 14px !important;
            padding: 1.5rem !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04) !important;
        }
        /* Primary Blue Button */
        div.stButton > button[kind="primary"] {
            background-color: #2563eb !important;
            color: #ffffff !important;
            border-radius: 8px !important;
            border: none !important;
            font-weight: 600 !important;
            width: 100%;
        }
        /* Answer Box */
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
# 2. HELPER FUNCTIONS (BEGINNER FRIENDLY)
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

    # 1. Try Supadata API first if key is available (avoids Streamlit Cloud IP block)
    if supadata_key:
        response = requests.get(
            "https://api.supadata.ai/v1/transcript",
            params={"url": f"https://youtu.be/{video_id}", "text": "true"},
            headers={"x-api-key": supadata_key},
            timeout=20,
        )
        if response.status_code == 200:
            content = response.json().get("content", "")
            if isinstance(content, str) and content.strip():
                return content.strip()

    # 2. Core YouTubeTranscriptApi method
    transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=["en", "hi"])
    transcript = " ".join(chunk.text for chunk in transcript_list)
    return transcript


def format_doc(retrieved_docs):
    """Joins retrieved chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


@st.cache_resource(show_spinner=False)
def build_rag_chain(video_id: str, manual_text: str, google_api_key: str):
    """Builds the core RAG pipeline: Split -> Embed -> FAISS -> Chain."""
    # Step 1: Get Transcript
    if manual_text.strip():
        transcript = manual_text.strip()
    else:
        transcript = get_video_transcript(video_id)

    # Step 2: Split Text into Chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])

    # Step 3: Create Embeddings & FAISS Vector Store
    embedding = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=google_api_key,
    )
    vector_store = FAISS.from_documents(chunks[:83], embedding)

    # Step 4: Setup Retriever
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    # Step 5: Setup Gemini LLM with Automatic Model Fallbacks
    gemini_models = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-helium"]
    llm = ChatGoogleGenerativeAI(
        model=gemini_models[0], google_api_key=google_api_key
    ).with_fallbacks(
        [ChatGoogleGenerativeAI(model=m, google_api_key=google_api_key) for m in gemini_models[1:]]
    )

    prompt = PromptTemplate(
        template="""You are a helpful assistant.
Answer ONLY from the provided transcript context, and give your answer clearly within 60-80 words.
If the context is insufficient, just say you don't know.
Reply in the same language as the user's question (English or Hindi).

{context}
Question: {question}""",
        input_variables=["context", "question"],
    )

    # Step 6: Build Parallel Chain & Parser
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
st.caption("Ask questions or generate summaries from any YouTube video using Gemini & FAISS.")

left_col, right_col = st.columns([1, 1.2], gap="large")

# --- LEFT PANEL: VIDEO INPUT ---
with left_col:
    with st.container(border=True):
        st.subheader("1. Enter YouTube Video")
        video_input = st.text_input(
            "YouTube Link or Video ID",
            placeholder="e.g., https://youtu.be/Vq4w8JAWjtE or Vq4w8JAWjtE",
        )
        video_id = extract_video_id(video_input)

        if video_id:
            st.video(f"https://www.youtube.com/watch?v={video_id}")

        with st.expander("Optional: Paste Transcript Manually (Backup)"):
            manual_transcript = st.text_area(
                "Paste transcript here if captions are blocked:",
                height=120,
            )

# --- RIGHT PANEL: QUESTION & ANSWER ---
with right_col:
    with st.container(border=True):
        st.subheader("2. Ask Anything About the Video")

        # Quick preset buttons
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
            placeholder="e.g., How is AI useful for making money?",
        )

        if st.button("Get Answer", type="primary"):
            google_key = get_api_key("GOOGLE_API_KEY")

            if not google_key:
                st.error("Please add `GOOGLE_API_KEY` in your `.env` file or Streamlit Secrets.")
            elif not video_id and not manual_transcript.strip():
                st.warning("Please enter a valid YouTube link/ID or paste a transcript.")
            elif not question.strip():
                st.warning("Please type a question first.")
            else:
                try:
                    with st.spinner("Reading transcript and generating answer..."):
                        chain = build_rag_chain(video_id, manual_transcript, google_key)
                        answer = chain.invoke(question)

                    st.markdown(
                        f'<div class="answer-box"><strong>Answer:</strong><br>{answer}</div>',
                        unsafe_allow_html=True,
                    )
                except TranscriptsDisabled:
                    st.error("No captions detected for this video!")
                except Exception as e:
                    st.error(f"Error: {e}")