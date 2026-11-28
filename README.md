# RAG Chatbot - Ask Your PDF
Upload any PDF -> Ask question -> Get answer from PDF only.

## Tech
Python, Streamlit, RAG, TF-IDF, Cosine Similarity, Chunking

## How it works
1. PDF -> Text Extraction (PyMuPDF)
2. Text -> Chunks (500 chars)
3. Chunks -> Vectors (TF-IDF)
4. Question -> Cosine Similarity -> Top 3 Chunks as Answer

## How to Run
pip install -r requirements.txt
streamlit run app.py

## Note
This version uses local TF-IDF retrieval - no OpenAI API key needed.
Production version can swap TF-IDF with FAISS + OpenAI Embeddings.
