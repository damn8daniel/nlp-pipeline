# NLP Pipeline

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-red)
![FastAPI](https://img.shields.io/badge/FastAPI-0.108%2B-009688)
![License](https://img.shields.io/badge/License-MIT-green)

Production-grade NLP pipeline featuring custom tokenizers, neural models, evaluation metrics, and a FastAPI serving layer.

## Features

| Component | Description |
|---|---|
| **BPE Tokenizer** | Byte-Pair Encoding built from scratch with configurable vocab size |
| **Text Classification** | BERT-based classifier with fine-tuning support |
| **NER** | BiLSTM-CRF with Viterbi decoding for named entity recognition |
| **Sentiment Analysis** | BiLSTM + self-attention with attention weight visualization |
| **Summarization** | Extractive (TextRank) and abstractive (Seq2Seq) pipelines |
| **Keyword Extraction** | TF-IDF, RAKE, and YAKE algorithms |
| **Language Detection** | Character n-gram profile matching |
| **Preprocessing** | Configurable multi-step text cleaning pipeline |
| **Word2Vec** | Skip-gram with negative sampling + pretrained embedding loading |
| **Model Registry** | Versioned model storage with A/B deployment support |
| **API Server** | FastAPI with batch processing, health checks, and Prometheus metrics |
| **Evaluation** | Accuracy, F1, BLEU, ROUGE metrics |

## Architecture

```mermaid
graph TB
    Client([Client]) --> API[FastAPI Server]
    API --> Preprocess[Preprocessing Pipeline]
    API --> Tokenizer[BPE Tokenizer]
    API --> Models[Model Layer]
    Models --> BERT[BERT Classifier]
    Models --> NER[BiLSTM-CRF NER]
    Models --> Sentiment[Sentiment BiLSTM]
    Models --> Summarizer[TextRank / Seq2Seq]
    Models --> Keywords[TF-IDF / RAKE / YAKE]
    Models --> LangDetect[Language Detector]
    Models --> W2V[Word2Vec]
    API --> Registry[Model Registry]
    Registry --> DB[(PostgreSQL)]
    API --> Cache[(Redis)]
    API --> Metrics[Prometheus]
```

## Quick Start

### Installation

```bash
# Install with all dependencies
pip install -e ".[dev]"
```

### Run Tests

```bash
pytest tests/ -v
```

### Start API Server

```bash
python -m nlp_pipeline.api.server
```

### Docker

```bash
cd docker
docker compose up --build
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/preprocess` | Text preprocessing |
| `POST` | `/tokenize` | BPE tokenization |
| `POST` | `/summarize` | Text summarization |
| `POST` | `/keywords` | Keyword extraction |
| `POST` | `/detect_language` | Language detection |

### Example Request

```bash
curl -X POST http://localhost:8000/keywords \
  -H "Content-Type: application/json" \
  -d '{"text": "Natural language processing enables machines to understand human language.", "method": "yake", "top_k": 5}'
```

## Project Structure

```
nlp-pipeline/
├── nlp_pipeline/
│   ├── tokenizers/
│   │   ├── base.py             # Tokenizer base class
│   │   └── bpe.py              # Byte-Pair Encoding from scratch
│   ├── models/
│   │   ├── classifier.py       # BERT-based text classifier
│   │   ├── ner.py              # BiLSTM-CRF named entity recognizer
│   │   ├── sentiment.py        # BiLSTM + self-attention sentiment
│   │   ├── summarizer.py       # TextRank + Seq2Seq summarization
│   │   ├── keywords.py         # TF-IDF, RAKE, YAKE extractors
│   │   ├── language_detector.py # Character n-gram detector
│   │   └── word2vec.py         # Skip-gram with negative sampling
│   ├── preprocessing/          # Configurable text cleaning
│   ├── evaluation/             # Metrics: accuracy, F1, BLEU, ROUGE
│   ├── api/
│   │   ├── server.py           # FastAPI application
│   │   └── schemas.py          # Pydantic request/response models
│   ├── registry/               # Versioned model storage, A/B deploy
│   └── utils/                  # Config, logging, helpers
├── tests/
│   ├── unit/                   # Unit tests per component
│   └── integration/            # API integration tests
├── configs/                    # Default configuration files
├── docker/                     # Docker Compose setup
├── Dockerfile
└── pyproject.toml
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| Deep Learning | PyTorch, Transformers |
| API | FastAPI + Uvicorn |
| Cache | Redis |
| Database | PostgreSQL + SQLAlchemy (async) |
| Metrics | Prometheus |
| NLP Libraries | NLTK, NetworkX, YAKE, rouge-score |
| Validation | Pydantic v2 |
| Testing | pytest, pytest-asyncio, pytest-cov |
| Linting | Ruff, mypy |
| Containerization | Docker, Docker Compose |

## License

MIT
