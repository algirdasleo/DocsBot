# DocsBot

A Streamlit-based chatbot application that ingests documents and provides intelligent responses using RAG (Retrieval-Augmented Generation) with PostgreSQL vector storage.

## Prerequisites

- Docker & Docker Compose
- `.env` file with required API keys (see `.env.example`)

## Getting Started

### 1. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
```

### 2. Start the Application

Start both the PostgreSQL database and Streamlit app using:

```bash
make up
```

This will:

- Start PostgreSQL 16 with pgvector extension in a Docker container
- Start the Streamlit app on `http://localhost:8501`
- Create the necessary database and collections

### 3. Access the Application

Open your browser and navigate to:

```
http://localhost:8501
```

## Available Commands

### Start Services

```bash
make up
```

Starts PostgreSQL, Streamlit app and MCP server in the background.

### View Logs

```bash
make logs
```

Shows real-time logs from both containers.

### Build Docker Image

```bash
make build
```

Rebuilds the application Docker image.

### Stop Services

```bash
make down
```

Stops and removes all running containers.
