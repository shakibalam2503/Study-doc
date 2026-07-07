import os
import tempfile
import shutil
import hashlib

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

load_dotenv()

st.set_page_config(
    page_title="StudyDoc — Your Reading Companion",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist+Mono:wght@400;500;600&family=Geist:wght@400;500;600&display=swap');

@font-face {
  font-family: 'Geist Pixel Square';
  src: url('https://cdn.jsdelivr.net/npm/geist@latest/dist/fonts/geist-pixel/GeistPixel-Square.woff2') format('woff2');
  font-weight: normal;
  font-style: normal;
  font-display: swap;
}

@font-face {
  font-family: 'Geist Pixel Grid';
  src: url('https://cdn.jsdelivr.net/npm/geist@latest/dist/fonts/geist-pixel/GeistPixel-Grid.woff2') format('woff2');
  font-weight: normal;
  font-style: normal;
  font-display: swap;
}

@font-face {
  font-family: 'Geist Pixel Circle';
  src: url('https://cdn.jsdelivr.net/npm/geist@latest/dist/fonts/geist-pixel/GeistPixel-Circle.woff2') format('woff2');
  font-weight: normal;
  font-style: normal;
  font-display: swap;
}

@font-face {
  font-family: 'Geist Pixel Triangle';
  src: url('https://cdn.jsdelivr.net/npm/geist@latest/dist/fonts/geist-pixel/GeistPixel-Triangle.woff2') format('woff2');
  font-weight: normal;
  font-style: normal;
  font-display: swap;
}

@font-face {
  font-family: 'Geist Pixel Line';
  src: url('https://cdn.jsdelivr.net/npm/geist@latest/dist/fonts/geist-pixel/GeistPixel-Line.woff2') format('woff2');
  font-weight: normal;
  font-style: normal;
  font-display: swap;
}

:root{
  --deep-black:           #050811;
  --sidebar-bg:           #0A0F1D;
  --card-bg:              #10172A;
  --card-bg-assistant:    #1E293B;
  --electric-blue:        #3B82F6;
  --electric-blue-hover:  #2563EB;
  --cyan-accent:          #06B6D4;
  --sky-blue:             #60A5FA;
  --text-white:           #F8FAFC;
  --text-muted:           #94A3B8;
  --blue-border:          rgba(59, 130, 246, 0.25);
  --blue-glow:            rgba(59, 130, 246, 0.15);
}

html, body, [class*="css"]  { font-family: 'Geist', sans-serif; }

.stApp{
  background:
    radial-gradient(1200px 600px at 100% -10%, var(--blue-glow), transparent 65%),
    var(--deep-black);
  color: var(--text-white);
}

section[data-testid="stSidebar"]{
  background: var(--sidebar-bg);
  border-right: 1px solid var(--blue-border);
}
section[data-testid="stSidebar"] * { color: var(--text-white) !important; }

.studydoc-title{
  font-family: 'Geist Pixel Square', monospace;
  font-weight: 700;
  font-size: 2.3rem;
  letter-spacing: 0.2px;
  color: var(--text-white);
  margin-bottom: 0.1rem;
  display:flex; align-items:center; gap:0.55rem;
  text-shadow: 0 0 20px rgba(59, 130, 246, 0.3);
}
.studydoc-sub{
  font-family: 'Geist Mono', monospace;
  font-size: 0.8rem;
  color: var(--sky-blue);
  letter-spacing: 0.06em;
  text-transform: uppercase;
  margin-bottom: 1.6rem;
  border-bottom: 1px solid var(--blue-border);
  padding-bottom: 0.9rem;
}

.shelf-label{
  font-family: 'Geist Pixel Square', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--sky-blue);
  margin: 1.1rem 0 0.35rem 0;
}

[data-testid="stFileUploaderDropzone"]{
  background: rgba(59, 130, 246, 0.04) !important;
  border: 1px dashed var(--electric-blue) !important;
  border-radius: 6px !important;
}

.stButton>button, .stDownloadButton>button{
  background: var(--electric-blue);
  color: var(--text-white) !important;
  border: 1px solid rgba(255, 255, 255, 0.15);
  border-radius: 4px;
  font-family: 'Geist Pixel Square', monospace;
  font-weight: 600;
  padding: 0.5rem 1rem;
  transition: all 0.15s ease;
  box-shadow: 0 4px 12px rgba(59, 130, 246, 0.25);
}
.stButton>button:hover{
  background: var(--electric-blue-hover);
  box-shadow: 0 4px 16px rgba(59, 130, 246, 0.4);
}

[data-testid="stChatMessage"]{
  background: var(--card-bg);
  color: var(--text-white);
  border-radius: 6px;
  border-left: 4px solid var(--cyan-accent);
  padding: 0.9rem 1.1rem;
  margin-bottom: 0.8rem;
  box-shadow: 0 4px 12px rgba(0,0,0,0.3);
  border-top: 1px solid var(--blue-border);
  border-right: 1px solid var(--blue-border);
  border-bottom: 1px solid var(--blue-border);
}
[data-testid="stChatMessage"] p { color: var(--text-white) !important; font-family: 'Geist', sans-serif; }
[data-testid="stChatMessageContent"] { color: var(--text-white) !important; }

.stChatMessage.assistant, div[data-testid="stChatMessage"]:has(div[aria-label*="assistant"]){
  background: var(--card-bg-assistant);
  border-left-color: var(--sky-blue);
  box-shadow: 0 4px 16px rgba(59, 130, 246, 0.1);
}

.tab-row{ display:flex; gap:0.4rem; flex-wrap: wrap; margin-top:0.55rem; }
.tab{
  font-family:'Geist Pixel Square', monospace;
  font-size: 0.72rem;
  background: rgba(59, 130, 246, 0.15);
  color: var(--sky-blue);
  border: 1px solid var(--blue-border);
  padding: 0.2rem 0.60rem;
  border-radius: 4px;
  box-shadow: 0 2px 6px rgba(0,0,0,0.15);
}

[data-testid="stChatInput"]{
  background: var(--sidebar-bg);
  border: 1px solid var(--blue-border);
}

hr{ border-color: var(--blue-border); }

.status-pill{
  font-family:'Geist Pixel Square', monospace;
  font-size:0.75rem;
  color: var(--sky-blue);
  border:1px solid var(--sky-blue);
  background: rgba(96, 165, 250, 0.1);
  border-radius: 999px;
  padding: 0.15rem 0.7rem;
  display:inline-block;
}
</style>
""",
    unsafe_allow_html=True,
)

@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")


@st.cache_resource(show_spinner=False)
def get_llm():
    return ChatMistralAI(model="mistral-small-2603", temperature=0, max_retries=2)


PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI reading assistant.
Use only the provided context to answer the question.
If the answer is not present in the context, say "I could not find the answer in the document."
Be concise and cite page numbers from the context when useful.""",
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}""",
        ),
    ]
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "persist_dir" not in st.session_state:
    st.session_state.persist_dir = None
if "doc_names" not in st.session_state:
    st.session_state.doc_names = []


def build_library(uploaded_files):
    all_chunks = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

    with st.status("Building your library…", expanded=True) as status:
        for f in uploaded_files:
            status.write(f"Reading **{f.name}**…")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(f.getvalue())
                tmp_path = tmp.name
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            for d in docs:
                d.metadata["source"] = f.name
            chunks = splitter.split_documents(docs)
            all_chunks.extend(chunks)
            os.unlink(tmp_path)

        status.write(f"Splitting into {len(all_chunks)} chunks…")

        if st.session_state.persist_dir and os.path.exists(st.session_state.persist_dir):
            shutil.rmtree(st.session_state.persist_dir, ignore_errors=True)
        persist_dir = tempfile.mkdtemp(prefix="studydoc_chroma_")

        status.write("Embedding chunks (first run downloads the model, be patient)…")
        embeddings = get_embeddings()
        vectorstore = Chroma.from_documents(
            documents=all_chunks,
            embedding=embeddings,
            persist_directory=persist_dir,
        )

        st.session_state.vectorstore = vectorstore
        st.session_state.persist_dir = persist_dir
        st.session_state.doc_names = [f.name for f in uploaded_files]
        st.session_state.messages = []
        status.update(label="Library ready.", state="complete")


with st.sidebar:
    st.markdown('<div class="shelf-label">Add to the shelf</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if st.button("Build library", use_container_width=True, disabled=not uploaded_files):
        build_library(uploaded_files)

    st.markdown('<div class="shelf-label">Currently loaded</div>', unsafe_allow_html=True)
    if st.session_state.doc_names:
        for name in st.session_state.doc_names:
            st.markdown(f"📄 {name}")
        st.markdown(
            '<span class="status-pill">● ready</span>', unsafe_allow_html=True
        )
    else:
        st.caption("No documents yet — upload a PDF above.")

    st.markdown('<div class="shelf-label">Retrieval settings</div>', unsafe_allow_html=True)
    k = st.slider("Passages to retrieve (k)", min_value=1, max_value=8, value=2)
    fetch_k = st.slider("Candidate pool (fetch_k)", min_value=4, max_value=20, value=10)
    lambda_mult = st.slider("Diversity (λ, MMR)", min_value=0.0, max_value=1.0, value=0.5)

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.markdown(
    '<div class="studydoc-title"> StudyDoc</div>'
    '<div class="studydoc-sub">Your personal reading companion — ask your documents anything</div>',
    unsafe_allow_html=True,
)

if st.session_state.vectorstore is None:
    st.info("Upload a PDF in the sidebar and click **Build library** to get started.")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("sources"):
                tabs_html = '<div class="tab-row">' + "".join(
                    f'<span class="tab">{s}</span>' for s in msg["sources"]
                ) + "</div>"
                st.markdown(tabs_html, unsafe_allow_html=True)

    query = st.chat_input("Ask a question about your document…")

    if query:
        st.session_state.messages.append({"role": "user", "content": query, "sources": []})
        with st.chat_message("user"):
            st.write(query)

        retriever = st.session_state.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": fetch_k, "lambda_mult": lambda_mult},
        )

        with st.chat_message("assistant"):
            with st.spinner("Reading through the pages…"):
                docs = retriever.invoke(query)
                context = "\n\n".join(d.page_content for d in docs)
                final_prompt = PROMPT.invoke({"context": context, "question": query})
                llm = get_llm()
                response = llm.invoke(final_prompt)

                sources = []
                for d in docs:
                    page = d.metadata.get("page", "?")
                    src = d.metadata.get("source", "document")
                    sources.append(f"{src} · p.{page}")
                sources = list(dict.fromkeys(sources))

            st.write(response.content)
            if sources:
                tabs_html = '<div class="tab-row">' + "".join(
                    f'<span class="tab">{s}</span>' for s in sources
                ) + "</div>"
                st.markdown(tabs_html, unsafe_allow_html=True)

        st.session_state.messages.append(
            {"role": "assistant", "content": response.content, "sources": sources}
        )
