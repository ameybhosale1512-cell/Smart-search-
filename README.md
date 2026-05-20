# Smart Search 🔍

Smart Search is an AI-powered document assistant and Retrieval-Augmented Generation (RAG) application built with **Streamlit**, **LangChain**, and **Ollama**. It allows users to upload PDF documents, build a personalized local vector index, and interactively query their documents using the powerful local **Qwen3.5** LLM.

## 🌟 Features

*   **Multi-User Authentication**: Secure user login with roles (User and Admin) using SQLAlchemy and bcrypt.
*   **Robust Document Processing**: Supports digital PDF extraction and automatically falls back to OCR (`pytesseract` & `pdf2image`) for scanned documents.
*   **Intelligent Chunking**: Employs `RecursiveCharacterTextSplitter` optimized for retaining context from tables and long sections.
*   **Local Vector Database**: Uses HuggingFace Embeddings (`all-MiniLM-L6-v2`) and **FAISS** for fast, local similarity search.
*   **Precision RAG Pipeline**: Powered by **Ollama (Qwen3.5)** with a highly structured prompt to prevent hallucinations and enforce factual responses.
*   **Admin Dashboard**: Dedicated interface for administrators to view system logs, user activities, and document statistics.
*   **Beautiful UI**: Custom CSS styling integrated into the Streamlit app for a polished, chat-like experience.

## 🛠️ Tech Stack

*   **Frontend**: Streamlit, Markdown, Custom HTML/CSS
*   **LLM & Orchestration**: LangChain, Ollama (`qwen3.5`), HuggingFace Transformers
*   **Database**: SQLite (via SQLAlchemy), FAISS (Vector Store)
*   **Document Processing**: PyMuPDF (`pypdf`), `pdf2image`, `pytesseract`
*   **Data Visualization**: Pandas, Plotly (in Admin Dashboard)

## 🚀 Getting Started

### Prerequisites

1.  **Python 3.9+** installed on your system.
2.  **Ollama** installed and running locally with the Qwen3.5 model.
    ```bash
    ollama run qwen3.5
    ```
3.  **Tesseract OCR** installed on your system.
    *   **Windows**: Download the installer from the [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki) GitHub page. Add the installation path to your system's PATH.
    *   **macOS**: `brew install tesseract`
    *   **Linux**: `sudo apt install tesseract-ocr`
4.  **Poppler** installed (required for `pdf2image`).
    *   **Windows**: Download from [poppler for windows](https://github.com/oschwartz10612/poppler-windows/releases/), and add the `bin` folder to your PATH.
    *   **macOS**: `brew install poppler`
    *   **Linux**: `sudo apt install poppler-utils`

### Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd smart_search
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # macOS/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

### Running the Application

Start the Streamlit application by running:

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 📖 Usage

1.  **Create an Account**: Upon first launch, navigate to the "Create Account" tab to register a new user. You can choose to be a `user` or an `admin`.
2.  **Sign In**: Log in with your newly created credentials.
3.  **Upload Documents**: Use the sidebar to upload one or more PDF files.
4.  **Process Documents**: Click "Process Documents" to chunk, embed, and index your PDFs into the FAISS vector database.
5.  **Chat**: Once processing is complete, ask the "Smarty" assistant questions about your documents in the main chat interface.

## 📂 Project Structure

```text
smart_search/
├── app.py               # Main Streamlit application entry point
├── rag_pipeline.py      # PDF processing, chunking, embedding, and RAG logic
├── auth.py              # User authentication and registration
├── database.py          # SQLAlchemy models and database setup
├── admin.py             # Admin dashboard UI and logic
├── inspect_faiss.py     # Utility to inspect FAISS vector indices
├── styles.css           # Custom UI styling
├── requirements.txt     # Python dependencies
└── data/                # Directory where user databases and FAISS indices are stored
```

