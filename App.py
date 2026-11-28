import streamlit as st
import fitz  # PyMuPDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("Ask Your PDF - RAG Chatbot")

uploaded = st.file_uploader("Upload PDF", type="pdf")
if uploaded:
    doc = fitz.open(stream=uploaded.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text() + "\n"

    # Chunking - 500 chars per chunk
    chunks = [text[i:i+500] for i in range(0, len(text), 500)]
    st.success(f"PDF loaded: {len(chunks)} chunks created")

    # Vector DB - TF-IDF (FAISS ki alternative, no API needed)
    vectorizer = TfidfVectorizer().fit(chunks)
    chunk_vectors = vectorizer.transform(chunks)

    question = st.text_input("Ask a question from PDF:")
    if question:
        q_vec = vectorizer.transform([question])
        scores = cosine_similarity(q_vec, chunk_vectors)[0]
        top_idx = scores.argsort()[-3:][::-1]

        st.subheader("Answer (from PDF only):")
        for idx in top_idx:
            if scores[idx] > 0.05:
                st.write(f"- {chunks[idx]}")
        st.caption(f"Top match score: {scores[top_idx[0]]:.2f} | Retrieval: TF-IDF + Cosine Similarity")
else:
    st.info("Upload any PDF to start asking questions.")
