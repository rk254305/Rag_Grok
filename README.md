# RAG with Groq API and Ollama Embeddings

A Retrieval-Augmented Generation (RAG) application built with Streamlit using:

- Groq LLM (llama-3.1-8b-instant)
- Ollama Embeddings (nomic-embed-text)
- FAISS Vector Store
- LangChain Retrieval Pipeline
- LangSmith Tracing

---

## Overview

This application allows users to ask questions answered using retrieved contextual knowledge instead of relying solely on the LLM.

Workflow:

1. Load documents from Wikipedia
2. Split text into chunks
3. Generate embeddings using Ollama
4. Store vectors in FAISS
5. Retrieve relevant context
6. Use Groq LLM to generate grounded answers

---

## Features

- Retrieval-Augmented Generation (RAG)
- Groq fast inference
- Ollama local embeddings
- FAISS similarity search
- LangSmith observability
- Streamlit interface
- Response time tracking

---

## Tech Stack

- Frontend: Streamlit
- LLM: Groq (llama-3.1-8b-instant)
- Embeddings: Ollama (nomic-embed-text)
- Vector Store: FAISS
- Framework: LangChain
- Tracing: LangSmith

---
