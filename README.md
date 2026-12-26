# TranscriptIQ — Bilingual YouTube RAG Chatbot


[![Live Demo](https://img.shields.io/badge/Live_Demo-VidSense_AI-2563eb?style=for-the-badge&logo=streamlit&logoColor=white)](https://youtuberagsystemchatbot.streamlit.app)

**TranscriptIQ** is an AI-powered Retrieval-Augmented Generation (RAG) web application built with **Streamlit** and **LangChain**. It extracts transcripts from any YouTube video (in English or Hindi), indexes them into a local vector database, and allows users to ask questions or generate instant summaries grounded strictly in the video's content.

---

## Key Features

- **Bilingual Support (English & Hindi):** Fetches English and Hindi transcripts using `youtube-transcript-api` and responds in the same language as the user's question.
- **Grounded RAG Pipeline:** Splits transcripts into semantic chunks (`RecursiveCharacterTextSplitter`), generates multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), and retrieves diverse context segments using **FAISS with MMR (Maximal Marginal Relevance)**.
- **Multi-Model Automatic Fallback:** Cycles through a free-tier LLM pool across **Google Gemini**, **Groq (Llama 3.3, Qwen, Gemma)**, and **OpenRouter** so responses stay reliable even if one provider hits rate limits.
- **One-Click Insights & Streaming UI:** Includes instant preset buttons (**Summary**, **Key Takeaways**, **Hindi Summary**) and real-time streaming answers inside a clean Streamlit interface.

---

## System Architecture

```text
YouTube URL / 11-Char Video ID
              │
              ▼
   [YouTube Transcript API] ────► Extracts EN / HI Captions
              │
              ▼
[RecursiveCharacterTextSplitter] ► Chunk Size: 1200 | Overlap: 200
              │
              ▼
[HuggingFace Multilingual Model] ► paraphrase-multilingual-MiniLM-L12-v2
              │
              ▼
  [FAISS Vector Database] ───────► MMR Search (k=8, fetch_k=20)
              │
              ▼
 [LangChain LCEL RAG Chain] ─────► Prompt + Context Grounding
              │
              ▼
  [Multi-Model Fallback Pool] ───► Gemini ──► Groq ──► OpenRouter
              │
              ▼
  [Streamlit Glassmorphic UI] ───► Real-Time Streaming Response
  

## Tech Stack

- **Frontend:** Streamlit (Custom Glassmorphic UI)
- **Orchestration:** LangChain (`LCEL`, `RunnableParallel`, `PromptTemplate`)
- **Vector Store & Embeddings:** FAISS (`faiss-cpu`), HuggingFace (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`)
- **Transcript Extraction:** `youtube-transcript-api`
- **LLM Providers:** Google Generative AI, Groq, OpenRouter

---

## Project Structure

```text
YT-RAG_SYSTEM_CHATBOT/
├── PROJECT/
│   ├── app.py                  # Streamlit RAG web application
│   └── YT_RAG_chatbot.ipynb    # MAIN SYSTEM
├── requirements.txt            # Project dependencies
├── .gitignore                  # Ignored files (.venv, .env, __pycache__)
└── README.md                   # Project documentation


