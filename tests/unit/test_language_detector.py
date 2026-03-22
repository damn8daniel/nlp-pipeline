"""Tests for language detection."""

from nlp_pipeline.models.language_detector import LanguageDetector


def _make_detector() -> LanguageDetector:
    det = LanguageDetector(n=3, top_ngrams=200)
    det.train({
        "en": [
            "the quick brown fox jumps over the lazy dog",
            "this is a sample english text with many common words and phrases used in everyday language",
        ],
        "es": [
            "el rapido zorro marron salta sobre el perro perezoso",
            "este es un texto de ejemplo en espanol con muchas palabras comunes",
        ],
        "fr": [
            "le rapide renard brun saute par dessus le chien paresseux",
            "ceci est un texte exemple en francais avec beaucoup de mots courants",
        ],
    })
    return det


class TestLanguageDetector:
    def test_detect_english(self):
        det = _make_detector()
        lang, conf = det.detect("this is a simple english sentence with common words")
        assert lang == "en"
        assert conf > 0

    def test_detect_spanish(self):
        det = _make_detector()
        lang, conf = det.detect("este es un texto en espanol con palabras comunes")
        assert lang == "es"

    def test_detect_top_k(self):
        det = _make_detector()
        results = det.detect_top_k("ceci est un texte en francais", k=3)
        assert len(results) == 3
        assert results[0][0] == "fr"

    def test_persistence(self):
        det = _make_detector()
        state = det.get_state()
        det2 = LanguageDetector()
        det2.load_state(state)
        lang, _ = det2.detect("this is english text")
        assert lang == "en"
