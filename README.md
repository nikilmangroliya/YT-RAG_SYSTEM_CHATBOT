# VidSense AI — Bilingual YouTube RAG Chatbot

[![Live Demo](https://img.shields.io/badge/Live_Demo-VidSense_AI-2563eb?style=for-the-badge&logo=streamlit&logoColor=white)](https://youtuberagsystemchatbot.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-LCEL_RAG-1C3C3C?style=for-the-badge)](https://www.langchain.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

**VidSense AI** is an AI-powered Retrieval-Augmented Generation (RAG) web application built with **Streamlit** and **LangChain**. It extracts transcripts from any YouTube video (in English or Hindi), indexes them into a local **FAISS** vector database using multilingual embeddings, and delivers concise, grounded answers and summaries powered by **Google Gemini** with automatic **Groq** fallback.

---

## Key Features

- **Cloud-Reliable Transcript Extraction:** Uses the **Supadata API** on cloud deployments (to bypass cloud IP blocks) alongside `youtube-transcript-api` and a manual transcript fallback option.
- **Bilingual Intelligence (English & Hindi):** Processes English and Hindi video captions seamlessly and responds in the exact language of the user's inquiry.
- **Grounded RAG Pipeline:** Splits transcripts into overlapping chunks (`RecursiveCharacterTextSplitter`), generates multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), and retrieves diverse context segments using **FAISS with MMR (Maximal Marginal Relevance)**.
- **Multi-Provider Automatic Fallback:** Uses **Google Gemini** (1M token context window) as the primary LLM and automatically falls back to active **Groq** models (`Llama`, `Qwen`) if rate limits occur.
- **Executive Poppins White UI:** Clean, distraction-free interface featuring one-click synthesis presets (*Key Insights*, *Executive Summary*, *Hindi Overview*).

---

## System Architecture

```text
YouTube URL / 11-Char Video ID
              │
              ▼
 [Supadata API / YT Transcript] ──► Extracts EN / HI Captions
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
  [Multi-Provider LLM Pool] ─────► Google Gemini ──► Groq Fallback
              │
              ▼
   [VidSense AI Streamlit UI] ───► Grounded Bilingual Response
