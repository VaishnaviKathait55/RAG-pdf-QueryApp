import streamlit as st
import os
import shutil
import time

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

load_dotenv()
GOOGLE_API_KEY = os.environ.get('GOOGLE_API_KEY')

DATA_PATH = "data"
CHROMA_PATH = "chroma"
PROMPT_TEMPLATE = """
Answer the following based only on the following context:
{context}

---

Answer the question based on the above context: {question}
"""

st.set_page_config(page_title="PDF RAG Chat", page_icon="📄")
st.title("📄 Chat with your PDFs")
st.caption("Powered by Gemini + Chroma + LangChain")

with st.sidebar:
    st.header("Setup")
    api_key_input = st.text_input("Google API Key", value=GOOGLE_API_KEY or "", type="password")
    uploaded_files = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)
    build_button = st.button("Build Knowledge Base")


def get_embeddings(api_key):
    return GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2",
        google_api_key=api_key
    )


def build_database(api_key):
    os.makedirs(DATA_PATH, exist_ok=True)

    for f in uploaded_files:
        with open(os.path.join(DATA_PATH, f.name), "wb") as out:
            out.write(f.read())

    with st.spinner("Loading and chunking PDFs..."):
        loader = PyPDFDirectoryLoader(DATA_PATH)
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50, length_function=len, is_separator_regex=False
        )
        chunks = splitter.split_documents(docs)

    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    embeddings = get_embeddings(api_key)
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    batch_size = 20
    progress = st.progress(0)
    status = st.empty()
    st.info(f"Processing {len(chunks)} chunks in batches — this may take a few minutes due to API rate limits.")
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        db.add_documents(batch)
        status.text(f"Embedded {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")
        progress.progress(min((i + batch_size) / len(chunks), 1.0))
        time.sleep(10)  # respect free-tier rate limit

    st.success(f"Knowledge base built from {len(chunks)} chunks across {len(uploaded_files)} file(s).")


def extract_text(response_content):
    if isinstance(response_content, list):
        return "\n".join(b.get("text", "") for b in response_content if isinstance(b, dict))
    return response_content


def query_database(query_text, api_key):
    embeddings = get_embeddings(api_key)
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    results = db.similarity_search_with_relevance_scores(query_text, k=3)
    if not results or results[0][1] < 0.5:
        return "No matching result found in the documents.", []

    context_text = "\n\n****\n\n".join(doc.page_content for doc, _ in results)
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)

    model = ChatGoogleGenerativeAI(model="gemini-3.5-flash", google_api_key=api_key)
    response = model.invoke(prompt)
    answer = extract_text(response.content)
    sources = [doc.metadata.get("source", "") for doc, _ in results]
    return answer, sources


if build_button:
    if not api_key_input:
        st.error("Please provide a Google API key.")
    elif not uploaded_files:
        st.error("Please upload at least one PDF.")
    else:
        build_database(api_key_input)

st.divider()

query = st.text_input("Ask a question about your documents")
ask_button = st.button("Ask")

if ask_button:
    if not api_key_input:
        st.error("Please provide a Google API key.")
    elif not os.path.exists(CHROMA_PATH):
        st.error("Build the knowledge base first (see sidebar).")
    elif not query:
        st.error("Please enter a question.")
    else:
        with st.spinner("Retrieving and generating answer..."):
            answer, sources = query_database(query, api_key_input)
        st.markdown("### Answer")
        st.write(answer)
        if sources:
            st.markdown("### Sources")
            for s in set(sources):
                st.caption(s)