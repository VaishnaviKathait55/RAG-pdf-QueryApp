from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import os
from dotenv import load_dotenv

load_dotenv()
GOOGLE_API_KEY = os.environ['GOOGLE_API_KEY']

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2", google_api_key=GOOGLE_API_KEY)
db = Chroma(persist_directory="chroma", embedding_function=embeddings)

query = input("Enter your question: ")
results = db.similarity_search_with_relevance_scores(query, k=5)

for doc, score in results:
    print(f"\nScore: {score:.4f}")
    print(f"Source: {doc.metadata.get('source')}")
    print(f"Content: {doc.page_content[:150]}...")