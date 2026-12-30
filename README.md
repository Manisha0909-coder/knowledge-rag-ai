# KnowledgeRAG AI

An AI-powered company knowledge assistant built using **Retrieval-Augmented Generation (RAG)**, hybrid search, and Large Language Models.

KnowledgeRAG AI retrieves relevant information from company documents and generates context-grounded answers with source references.

## Features

- Document ingestion and text preprocessing.
- Recursive text chunking with configurable chunk size and overlap.
- Semantic embeddings using Sentence Transformers.
- Persistent vector storage using ChromaDB.
- Hybrid retrieval combining semantic search and BM25.
- Reciprocal Rank Fusion (RRF) for combining retrieval results.
- Grounded answer generation using OpenRouter.
- Abstention when relevant information is unavailable.
- FastAPI endpoints for querying and application health.
- Automated unit, integration, API, and reliability tests.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| API | FastAPI |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Ranking Fusion | Reciprocal Rank Fusion |
| LLM Integration | OpenRouter |
| LLM Client | OpenAI Python SDK |
| Testing | Pytest |
| Containerization | Docker |
| Public Demo | Cloudflare Quick Tunnel |

## Architecture

```text
Company Documents
       |
       v
Document Ingestion
       |
       v
Text Chunking
       |
       v
Embedding Generation
       |
       v
ChromaDB Vector Storage
       |
       v
     User Query
       |
       v
Query Embedding + BM25
       |
       v
Hybrid Retrieval
       |
       v
Reciprocal Rank Fusion
       |
       v
Relevant Context
       |
       v
OpenRouter LLM
       |
       v
Grounded Answer + Sources
```

## Project Structure

```text
knowledge-rag-ai/
│
├── app/
│   ├── api/
│   ├── chunking/
│   ├── embeddings/
│   ├── evaluation/
│   ├── generation/
│   ├── ingestion/
│   └── retrieval/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── evaluation/
│
├── scripts/
├── tests/
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile
├── requirements.txt
└── README.md
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
cd knowledge-rag-ai
```

### 2. Create a virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env`