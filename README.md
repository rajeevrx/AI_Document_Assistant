# AI Document Assistant using LangChain & RAG

## Project Overview

The AI Document Assistant is an intelligent PDF question-answering application built using Retrieval-Augmented Generation (RAG). It allows users to upload PDF documents and ask questions based on their content.

The system retrieves relevant information from uploaded documents and uses a Large Language Model (LLM) to generate context-aware answers.

## Key Features

- Upload and process PDF documents.
- Extract text from PDF files.
- Split documents into smaller chunks.
- Generate vector embeddings using Hugging Face.
- Store and retrieve document embeddings using FAISS.
- Perform semantic search to find relevant information.
- Generate answers using the Groq LLM API.
- Answer questions based on the uploaded document context.

## Technologies Used

- **Python** – Core programming language.
- **LangChain** – LLM application development and document processing.
- **RAG (Retrieval-Augmented Generation)** – Document-based question answering.
- **FAISS** – Vector database for similarity search.
- **Hugging Face Embeddings** – Text embedding generation.
- **Groq API** – LLM inference and response generation.
- **PyPDF** – PDF text extraction.
- **Streamlit** – User interface.

## System Architecture

The project follows a Retrieval-Augmented Generation workflow:

1. **Document Upload:** User uploads a PDF document.
2. **Text Extraction:** Extract text from the PDF using PyPDF.
3. **Text Chunking:** Split extracted text into smaller chunks using Recursive Character Text Splitter.
4. **Embedding Generation:** Convert text chunks into vector embeddings using Hugging Face.
5. **Vector Storage:** Store embeddings in the FAISS vector database.
6. **Semantic Retrieval:** Retrieve relevant chunks based on the user's question.
7. **LLM Response Generation:** Pass the retrieved context and question to the Groq LLM.
8. **Answer Generation:** Generate a context-aware response for the user.

## RAG Architecture

```text
       PDF Upload
           |
           v
     Text Extraction
           |
           v
      Text Chunking
           |
           v
   Hugging Face Embeddings
           |
           v
      FAISS Vector Store
           |
           v
      User Question
           |
           v
    Semantic Retrieval
           |
           v
   Relevant Document Chunks
           |
           v
       Groq LLM
           |
           v
    Generated Answer
```

## Project Structure

```text
AI-Document-Assistant/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
│
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-github-repository-url>
cd AI-Document-Assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install
