# MongoDB RAG Chatbot (Streamlit + LangChain + OpenRouter)

## Project Overview

This project is a **Retrieval-Augmented Generation (RAG) system** that allows you to:

- Load a PDF document
- Convert it into embeddings
- Store embeddings in **MongoDB Atlas (Vector Search)**
- Perform **semantic search** on the document
- Retrieve relevant text chunks based on a user query
- Gives answer or response for the User query

It includes a **Streamlit UI** for interaction.

---

## How It Works

PDF → Text Splitting → Embeddings → MongoDB Vector DB

↓

User Query → Embedding → Vector Search → Top Results


---

## Tech Stack

- Python
- Streamlit (UI)
- LangChain (document processing)
- OpenRouter / OpenAI (embeddings)
- MongoDB Atlas (Vector Search)
- pymongo

---

## Features

- Load PDF from URL or local path
- Split text into chunks
- Generate embeddings
- Store in MongoDB Atlas
- Perform semantic vector search
- Simple Streamlit interface

---

## Prerequisites

You need:

- Python (recommended: 3.10 or 3.11)
- MongoDB Atlas cluster
- OpenRouter API key

---

## Environment Variables

Create a `.env` file:

OPEN_ROUTER_API_KEY=your_api_key

MONGODB_URI=your_mongodb_connection_string


---

# Installation & Running (Using uv)

## 1. Install uv (if not installed)

pip install uv

## 2. Initialize Project

uv init rag-chatbot

cd rag-chatbot

## 3. Create Virtual Environment

uv venv

## Activate:

source .venv/bin/activate       (Linux / Mac)

.venv\Scripts\activate      (Windows)

## 4. Install Dependencies

uv add -r requirements.txt

## 5. Run the App

uv run streamlit run app.py