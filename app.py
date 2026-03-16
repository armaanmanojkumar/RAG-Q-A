import streamlit as st
from src.loader import load_document
from src.chunker import chunk_text
from src.embedder import build_index
from src.retriever import retrieve
from src.generator import load_generator, generate_answer
import os, tempfile

st.set_page_config(page_title="RAG Document Q&A", layout="wide")

st.title(" RAG Document Q&A")
st.caption("made by Armaan ")

# Session state 
for key, val in [("index", None), ("chunks", []), ("history", []), ("generator", None)]:
    if key not in st.session_state:
        st.session_state[key] = val

# Sidebar 
with st.sidebar:
    st.header("1. Load Document")

    source = st.radio("Source", ["Upload PDF", "Paste Text"])
    raw_text = ""

    if source == "Upload PDF":
        uploaded = st.file_uploader("Choose a PDF", type="pdf")
        if uploaded:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            raw_text = load_document(tmp_path)
            os.unlink(tmp_path)
            st.success(f"Loaded {len(raw_text):,} characters")
    else:
        raw_text = st.text_area("Paste your text here", height=220)

    st.divider()
    st.subheader("Chunking settings")
    chunk_size    = st.slider("Chunk size (words)", 50, 400, 150, 25)
    chunk_overlap = st.slider("Overlap (words)", 0, 100, 25, 5)

    st.divider()
    if st.button("Build Index", disabled=not raw_text, use_container_width=True):
        with st.spinner("Chunking text..."):
            chunks = chunk_text(raw_text, chunk_size, chunk_overlap)
        with st.spinner(f"Embedding {len(chunks)} chunks (first run downloads ~90 MB model)..."):
            index = build_index(chunks)
        st.session_state.chunks  = chunks
        st.session_state.index   = index
        st.session_state.history = []
        st.success(f"Index ready — {len(chunks)} chunks")

    if st.session_state.index:
        st.metric("Chunks indexed", len(st.session_state.chunks))

  

# Load generator once 
if st.session_state.generator is None:
    with st.spinner("Loading generation model (first run only ~250 MB)..."):
        st.session_state.generator = load_generator()

#  Main area 
if not st.session_state.index:
    st.info("👈 Load a document and click **Build Index** to get started.")
    st.stop()

st.header("2. Ask a Question")

# Chat history
for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        with st.expander("Context chunks used"):
            for i, chunk in enumerate(turn["sources"], 1):
                st.markdown(f"**Chunk {i}:** {chunk[:300]}{'...' if len(chunk) > 300 else ''}")

query = st.chat_input("Ask something about your document...")
if query:
    with st.spinner("Searching and generating answer..."):
        top_chunks = retrieve(query, st.session_state.index, st.session_state.chunks, top_k=4)
        answer     = generate_answer(query, top_chunks, st.session_state.generator)

    st.session_state.history.append({
        "question": query,
        "answer":   answer,
        "sources":  top_chunks,
    })
    st.rerun()
