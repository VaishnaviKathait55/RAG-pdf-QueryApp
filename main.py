import argparse
import shutil
import os
import time

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()
GOOGLE_API_KEY = os.environ['GOOGLE_API_KEY']

DATA_PATH = "data"
CHROMA_PATH = "chroma"
PROMPT_TEMPLATE = """
Answer the following based only on the following context:
{context}

---

Answer the question based on the above context: {question}
"""


def create_db():
    docs = _loadDocuments()
    chunks = _splitText(docs)
    _saveToChroma(chunks)


def _loadDocuments():
    pdf_loader = PyPDFDirectoryLoader(DATA_PATH)
    data = pdf_loader.load()
    return data


def _splitText(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(docs)
    return chunks


def _get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2",
        google_api_key=GOOGLE_API_KEY
    )


def _saveToChroma(chunks):
    # remove if exists
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    embeddings = _get_embeddings()

    # Create an empty Chroma DB first
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    batch_size = 20  # stay safely under the 100/min free-tier limit
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        db.add_documents(batch)
        print(f"Embedded batch {i // batch_size + 1} ({len(batch)} chunks)")
        time.sleep(10)  # pause between batches to respect rate limit

    print(f"{len(chunks)} chunks saved.")


def run_app(query_text):
    # initialize the DB
    embedding_function = _get_embeddings()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # Search the database for similarity
    results = db.similarity_search_with_relevance_scores(query_text, k=3)
    if not results or results[0][1] < 0.5:  # Adjust threshold as needed
        print("No Matching Result")
        return

    context_text = "\n\n****\n\n".join([doc.page_content for doc, _ in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    print(f"Printing Prompt: \n--------------------\n {prompt}")

    model = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        google_api_key=GOOGLE_API_KEY
    )
    response = model.invoke(prompt)

    # Show sources and response
    sources = [doc.metadata.get("source", "") for doc, _ in results]
    # print(f"Response: {response.content} \n\nSources: {sources}")
    
    def _extract_text(response_content):
        # Newer Gemini responses return a list of content blocks
        if isinstance(response_content, list):
            return "\n".join(
                block.get("text", "") for block in response_content if isinstance(block, dict)
            )
        return response_content

    answer_text = _extract_text(response.content)
    print(f"Response: {answer_text} \n\nSources: {sources}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="App to query bible lessons")
    parser.add_argument("query", type=str, nargs="?", help="The text for querying")
    parser.add_argument("--createdb", action="store_true", help="Create vector database embeddings")
    args = parser.parse_args()

    if args.createdb:
        print("Creating Database")
        create_db()
    elif args.query:
        query = args.query
        print("Querying App")
        run_app(query)
    else:
        print("No arguments provided")