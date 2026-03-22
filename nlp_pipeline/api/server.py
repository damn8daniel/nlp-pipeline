"""FastAPI application with batch processing endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException

from nlp_pipeline import __version__
from nlp_pipeline.api.schemas import (
    ClassifyRequest,
    ClassifyResponse,
    HealthResponse,
    KeywordRequest,
    KeywordResponse,
    LanguageRequest,
    LanguageResponse,
    PreprocessRequest,
    PreprocessResponse,
    SummarizeRequest,
    SummarizeResponse,
    TokenizeRequest,
    TokenizeResponse,
)
from nlp_pipeline.models.keywords import KeywordExtractor
from nlp_pipeline.models.language_detector import LanguageDetector
from nlp_pipeline.models.summarizer import TextRankSummarizer
from nlp_pipeline.preprocessing.pipeline import PreprocessingPipeline
from nlp_pipeline.tokenizers.bpe import BPETokenizer
from nlp_pipeline.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Application state (populated on startup)
# ---------------------------------------------------------------------------


class AppState:
    tokenizer: BPETokenizer | None = None
    preprocessor: PreprocessingPipeline | None = None
    summarizer: TextRankSummarizer | None = None
    keyword_extractors: dict[str, KeywordExtractor] = {}
    language_detector: LanguageDetector | None = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    setup_logging("INFO")
    logger.info("Starting NLP Pipeline API", version=__version__)

    # Lightweight components that don't need GPU.
    state.preprocessor = PreprocessingPipeline()
    state.summarizer = TextRankSummarizer()
    state.keyword_extractors = {
        "rake": KeywordExtractor("rake"),
        "yake": KeywordExtractor("yake"),
    }

    # Language detector with minimal built-in data.
    state.language_detector = LanguageDetector()
    state.language_detector.train({
        "en": ["the quick brown fox jumps over the lazy dog. this is a sample english text with common words and phrases."],
        "es": ["el rapido zorro marron salta sobre el perro perezoso. este es un texto de ejemplo en espanol con palabras comunes."],
        "fr": ["le rapide renard brun saute par dessus le chien paresseux. ceci est un texte exemple en francais avec des mots communs."],
        "de": ["der schnelle braune fuchs springt ueber den faulen hund. dies ist ein beispieltext auf deutsch mit haeufigen woertern."],
        "ru": ["быстрая коричневая лиса прыгает через ленивую собаку. это пример текста на русском языке с распространенными словами."],
    })

    logger.info("API ready")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="NLP Pipeline API",
    version=__version__,
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(version=__version__)


@app.post("/preprocess", response_model=PreprocessResponse)
async def preprocess(req: PreprocessRequest) -> PreprocessResponse:
    pipeline = (
        PreprocessingPipeline(req.steps) if req.steps else state.preprocessor
    )
    if pipeline is None:
        raise HTTPException(503, "Preprocessor not ready")
    return PreprocessResponse(texts=pipeline.process_batch(req.texts))


@app.post("/tokenize", response_model=TokenizeResponse)
async def tokenize(req: TokenizeRequest) -> TokenizeResponse:
    if state.tokenizer is None:
        raise HTTPException(503, "Tokenizer not loaded. Train or load a BPE model first.")
    ids = state.tokenizer.encode(req.text)
    return TokenizeResponse(token_ids=ids)


@app.post("/summarize", response_model=SummarizeResponse)
async def summarize(req: SummarizeRequest) -> SummarizeResponse:
    if req.method == "textrank":
        if state.summarizer is None:
            raise HTTPException(503, "Summarizer not ready")
        summary = state.summarizer.summarize(req.text)
        return SummarizeResponse(summary=summary)
    raise HTTPException(501, f"Method '{req.method}' not yet deployed")


@app.post("/keywords", response_model=KeywordResponse)
async def keywords(req: KeywordRequest) -> KeywordResponse:
    extractor = state.keyword_extractors.get(req.method)
    if extractor is None:
        # Create on the fly for tfidf (needs fit — return raw RAKE instead).
        extractor = KeywordExtractor(req.method)
    kws = extractor.extract(req.text, top_k=req.top_k)
    return KeywordResponse(keywords=kws)


@app.post("/detect_language", response_model=LanguageResponse)
async def detect_language(req: LanguageRequest) -> LanguageResponse:
    if state.language_detector is None:
        raise HTTPException(503, "Language detector not ready")
    results = []
    for text in req.texts:
        top = state.language_detector.detect_top_k(text, k=req.top_k)
        results.append([{"language": lang, "confidence": conf} for lang, conf in top])
    return LanguageResponse(results=results)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def run() -> None:
    import uvicorn

    from nlp_pipeline.utils.config import get_settings

    settings = get_settings()
    uvicorn.run(
        "nlp_pipeline.api.server:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        log_level=settings.log_level.lower(),
    )
