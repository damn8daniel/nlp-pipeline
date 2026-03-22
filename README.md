# NLP Pipeline

Production-grade NLP pipeline in Python featuring custom tokenizers, neural models, evaluation metrics, and a FastAPI serving layer.

## Features

| Component | Description |
|---|---|
| **BPE Tokenizer** | Byte-Pair Encoding from scratch |
| **Text Classification** | BERT-based with fine-tuning |
| **NER** | BiLSTM-CRF with Viterbi decoding |
| **Sentiment Analysis** | BiLSTM + self-attention with visualization |
| **Summarization** | Extractive (TextRank) + Abstractive (Seq2Seq) |
| **Keyword Extraction** | TF-IDF, RAKE, YAKE |
| **Language Detection** | Character n-gram profiles |
| **Preprocessing** | Configurable multi-step pipeline |
| **Word2Vec** | Skip-gram with negative sampling + pretrained loading |
| **API Server** | FastAPI with batch processing |
| **Evaluation** | Accuracy, F1, BLEU, ROUGE |
| **Model Registry** | Versioned storage with A/B deployment |

## Quick Start

```bash
# Install
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Start API server
python -m nlp_pipeline.api.server
```

## Docker

```bash
cd docker
docker compose up --build
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/preprocess` | Text preprocessing |
| POST | `/tokenize` | BPE tokenization |
| POST | `/summarize` | Text summarization |
| POST | `/keywords` | Keyword extraction |
| POST | `/detect_language` | Language detection |

## Tech Stack

- Python 3.11+
- PyTorch
- FastAPI + Uvicorn
- Redis
- PostgreSQL + SQLAlchemy
- Docker

## Project Structure

```
nlp_pipeline/
  tokenizers/     # BPE tokenizer from scratch
  models/         # BERT classifier, BiLSTM-CRF, sentiment, summarizer, Word2Vec
  preprocessing/  # Configurable text cleaning pipeline
  evaluation/     # Metrics: accuracy, F1, BLEU, ROUGE
  api/            # FastAPI server with batch endpoints
  registry/       # Versioned model storage + A/B deployment
  utils/          # Config, logging
tests/
  unit/           # Unit tests for each component
  integration/    # API integration tests
configs/          # Default configuration
docker/           # Docker Compose setup
```

## License

MIT
