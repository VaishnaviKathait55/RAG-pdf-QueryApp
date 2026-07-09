# 📄 RAG PDF Query App

A Retrieval-Augmented Generation (RAG) application that lets you upload PDF documents and ask natural-language questions about their content. The app retrieves the most relevant chunks of text from your documents and uses Google's Gemini models to generate grounded, context-aware answers — complete with source references.

Built as a hands-on project to understand the core RAG pipeline: document loading → chunking → embedding → vector storage → retrieval → generation.

---

## ✨ Features

- **PDF ingestion** — load one or more PDFs from a local directory
- **Automatic chunking** — splits documents into overlapping text chunks for better retrieval granularity
- **Semantic search** — uses Google Gemini embeddings + [Chroma](https://www.trychroma.com/) vector database to find the most relevant content for a given question
- **Grounded answers** — generates responses using Gemini, strictly based on retrieved context (reduces hallucination)
- **Source attribution** — every answer includes which PDF(s) it was sourced from
- **Relevance filtering** — low-confidence matches are rejected instead of returning irrelevant answers
- **Streamlit UI** — simple web interface for uploading PDFs and asking questions, in addition to a CLI mode
- **Rate-limit aware** — batches embedding requests to stay within free-tier API limits

---

## 🏗️ How It Works

```
PDF files → Load & Split → Chunk → Embed (Gemini) → Store (Chroma) 
                                                          ↓
User Question → Embed (Gemini) → Similarity Search → Retrieve top-k chunks
                                                          ↓
                              Context + Question → Gemini → Answer + Sources
```

1. **Loading**: PDFs are read from the `data/` directory using `PyPDFDirectoryLoader`.
2. **Chunking**: Documents are split into ~500-character chunks with 50-character overlap using `RecursiveCharacterTextSplitter`, preserving context across chunk boundaries.
3. **Embedding**: Each chunk is converted into a vector using Google's `gemini-embedding-2` model.
4. **Storage**: Vectors are persisted locally in a Chroma database (`chroma/` directory).
5. **Retrieval**: When a question is asked, it's embedded the same way, and Chroma returns the top-k most similar chunks along with relevance scores.
6. **Generation**: Retrieved chunks are inserted into a prompt template and sent to Gemini, which generates an answer using only the provided context.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| LLM & Embeddings | Google Gemini (`gemini-embedding-2`, `gemini-3.5-flash`) |
| Orchestration | LangChain |
| Vector Database | Chroma |
| PDF Parsing | `pypdf` / `PyPDFDirectoryLoader` |
| Web UI | Streamlit |
| Language | Python 3.11 |

> **Note:** This project was originally built using OpenAI's API and was migrated to Google Gemini to avoid paid API costs during development. All embedding and generation calls now use Gemini's free tier.

---

## 📂 Project Structure

```
RAG-pdf-QueryApp/
├── data/               # Place your PDF files here
├── chroma/             # Auto-generated vector database (not committed to git)
├── main.py             # CLI entry point (create DB / query)
├── app.py              # Streamlit web UI
├── requirements.txt    # Python dependencies
├── .env                # API keys (not committed to git)
├── .env.example        # Template for required environment variables
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- A free [Google AI Studio API key](https://aistudio.google.com/apikey)

### 1. Clone and set up a virtual environment
```bash
git clone <your-repo-url>
cd RAG-pdf-QueryApp

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables
Copy `.env.example` to `.env` and add your API key:
```
GOOGLE_API_KEY=your-gemini-api-key-here
```

### 4. Add your documents
Create a `data/` folder (if it doesn't exist) and place your PDF files inside it:
```bash
mkdir data
# copy your PDFs into data/
```

---

## 💻 Usage

### Option A — Command Line

**Build the vector database:**
```bash
python main.py --createdb
```
This loads all PDFs in `data/`, splits them into chunks, generates embeddings, and saves them to the `chroma/` directory.

**Ask a question:**
```bash
python main.py "ask your question here..."
```

### Option B — Streamlit Web App
```bash
streamlit run app.py
```
This opens a browser interface where you can:
1. Upload PDF(s) via the sidebar
2. Click **"Build Knowledge Base"** to process and embed the documents
3. Type a question and click **"Ask"** to get a grounded answer with sources

---

## ⚙️ Configuration Notes

- **Chunk size / overlap**: Controlled in `_splitText()` — currently `chunk_size=500`, `chunk_overlap=50`. Larger chunks give more context per retrieval but reduce precision; smaller chunks do the opposite.
- **Relevance threshold**: Answers are only generated if the top retrieved chunk scores above `0.5` similarity. This threshold was empirically tuned — different embedding models and document types can shift the "correct" score range, so recalibrate if you swap embedding models.
- **Rate limiting**: Embedding requests are sent in batches of 20 with a delay between batches to stay within Gemini's free-tier request limits. Adjust `batch_size` and the delay in `_saveToChroma()` if you're on a paid tier.

---

## 🧠 What This Project Demonstrates

- End-to-end RAG pipeline design and implementation
- Vector embeddings and semantic similarity search
- Prompt engineering for context-grounded generation
- API migration (OpenAI → Gemini) and adapting to provider-specific response formats
- Debugging real-world issues: API rate limits, deprecated model names, similarity threshold calibration, and evolving SDK response structures

---

## 📌 Known Limitations

- Relevance threshold is a static value and may need tuning per document type/embedding model
- No support for scanned/image-based PDFs (text must be extractable, not OCR'd)
- Single local Chroma instance — not designed for concurrent multi-user production use as-is

---

## 🗺️ Possible Future Improvements

- Add OCR support for scanned documents
- Support additional file types (DOCX, TXT, HTML)
- Add conversation memory for follow-up questions
- Add an evaluation harness (e.g., RAGAS) to measure retrieval and answer quality
- Deploy to Streamlit Community Cloud for a live public demo

---

## 📄 License

This project is open source and available for learning purposes.