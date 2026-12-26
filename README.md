# TranscriptIQ — Bilingual YouTube RAG Chatbot

**TranscriptIQ** is an AI-powered Retrieval-Augmented Generation (RAG) web application built with **Streamlit** and **LangChain**. It extracts transcripts from any YouTube video (in English or Hindi), indexes them into a local vector database, and allows users to ask questions or generate instant summaries grounded strictly in the video's content.

---

## Key Features

- **Bilingual Support (English & Hindi):** Fetches English and Hindi transcripts using `youtube-transcript-api` and responds in the same language as the user's question.
- **Grounded RAG Pipeline:** Splits transcripts into semantic chunks (`RecursiveCharacterTextSplitter`), generates multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), and retrieves diverse context segments using **FAISS with MMR (Maximal Marginal Relevance)**.
- **Multi-Model Automatic Fallback:** Cycles through a free-tier LLM pool across **Google Gemini**, **Groq (Llama 3.3, Qwen, Gemma)**, and **OpenRouter** so responses stay reliable even if one provider hits rate limits.
- **One-Click Insights & Streaming UI:** Includes instant preset buttons (**Summary**, **Key Takeaways**, **Hindi Summary**) and real-time streaming answers inside a clean Streamlit interface.

---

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
│   ├── app.py                  # Main Streamlit RAG web application
│   └── YT_RAG_chatbot.ipynb    # Experimental Jupyter Notebook
├── requirements.txt            # Project dependencies
├── .gitignore                  # Ignored files (.venv, .env, __pycache__)
└── README.md                   # Project documentation
