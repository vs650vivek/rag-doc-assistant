"""Streamlit chat UI.

    pip install -e ".[ui]"
    streamlit run app.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from rag_assistant.pipeline import RAGPipeline

st.set_page_config(page_title="RAG Document Assistant", page_icon="📚")
st.title("📚 RAG Document Assistant")
st.caption("Ask questions about your documents. Every answer cites its sources.")


@st.cache_resource(show_spinner="Indexing documents...")
def build(folder: str, mode: str) -> RAGPipeline:
    return RAGPipeline.from_folder(folder, mode=mode)


with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload .md, .txt or .pdf", type=["md", "txt", "pdf"],
                               accept_multiple_files=True)
    mode = st.selectbox("Retrieval", ["bm25", "hybrid", "dense"],
                        help="hybrid/dense need: pip install -e '.[dense]'")
    k = st.slider("Chunks to retrieve", 1, 8, 4)

if uploads:
    folder = Path(tempfile.mkdtemp())
    for f in uploads:
        (folder / f.name).write_bytes(f.getvalue())
    folder = str(folder)
else:
    folder = os.getenv("DOCS_DIR", "sample_docs")

pipe = build(folder, mode)
st.sidebar.success(f"{len(pipe.chunks)} chunks indexed · answers by `{pipe.generator.name}`")

if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    st.chat_message(role).markdown(content)

if question := st.chat_input("e.g. How can I reduce Snowflake costs?"):
    st.chat_message("user").markdown(question)
    ans = pipe.ask(question, k)
    sources = "\n".join(f"- [{s['n']}] {s['citation']}" for s in ans.sources)
    reply = f"{ans.answer}\n\n**Sources**\n{sources}" if sources else ans.answer
    st.chat_message("assistant").markdown(reply)
    st.session_state.history += [("user", question), ("assistant", reply)]
