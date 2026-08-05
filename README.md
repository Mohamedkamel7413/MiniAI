# MiniAI Platform

A reusable AI microservices framework built around a modular core: an embedding service, a vector retriever, an LLM wrapper, and a tool-calling agent orchestrator, all exposed via FastAPI and powered by the Anthropic Claude API.

## What It Does

MiniAI is a Retrieval-Augmented Generation (RAG) and autonomous agent framework. Instead of just answering from a static prompt, the agent can decide for itself when it needs to query an indexed document store to answer a question, using Claude's tool-calling capabilities to orchestrate retrieval on demand.

## Key Features

- Modular Core Components: embedding service, vector retriever, LLM wrapper, and agent orchestrator are independently swappable modules
- Tool-Calling Agent: Claude decides when to invoke retrieval tools rather than always retrieving blindly, reducing unnecessary latency and cost
- Retrieval-Augmented Generation (RAG): documents are embedded and indexed in ChromaDB for semantic retrieval
- Performance Optimizations: embedding caching and batched encoding reduce redundant API calls
- Non-Blocking Indexing: large-document indexing is offloaded to a Redis-backed background worker (RQ) so API responses stay fast
- Fully Tested: unit tests, API tests, and Locust load tests validate a 0% failure rate under 20 concurrent users with median latency under 25ms
- Containerized and CI/CD-Ready: Docker plus docker-compose setup with a GitHub Actions pipeline and a deployment script for Google Cloud Run

## Tech Stack

| Layer | Technology |
|---|---|
| API Framework | Python, FastAPI |
| LLM | Anthropic Claude API |
| Vector Store | ChromaDB |
| Background Jobs | Redis, RQ |
| Testing | Pytest, Locust |
| Deployment | Docker, docker-compose, GitHub Actions, Google Cloud Run |

## Getting Started

### Prerequisites
- Python 3.10+
- Docker and docker-compose
- An Anthropic Claude API key
- Redis (or use the bundled docker-compose service)

### Run with Docker (recommended)

git clone https://github.com/Mohamedkamel7413/MiniAI.git
cd MiniAI
cp .env.example .env
docker-compose up --build

### Run Locally

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload

The API docs will be available at http://localhost:8000/docs (FastAPI's built-in Swagger UI).

## Running Tests

pytest tests/
locust -f tests/locustfile.py

## Why This Project

MiniAI was built to explore production-grade patterns for LLM applications beyond a simple prompt-response wrapper: agent decision-making, background processing for long-running tasks, caching strategies for embeddings, and validating reliability under concurrent load.

## Author

Mohamed Kamel Ahmed
GitHub: https://github.com/Mohamedkamel7413
LinkedIn: https://linkedin.com/in/mohamed-kamel-ahmed-133727348
