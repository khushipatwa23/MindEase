"""Loads the emotions dataset and finds the best-matching intent for a message.

Two interchangeable matchers are provided:

* ``MiniLMMatcher``: semantic search with sentence-transformers (best quality).
  Pattern embeddings are cached on disk, so later startups take about a second.
* ``TfidfMatcher``: a lightweight scikit-learn fallback that needs no model
  download and starts instantly. It is used when MiniLM is unavailable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Intent:
    tag: str
    patterns: list[str] = field(default_factory=list)
    responses: list[str] = field(default_factory=list)
    activities: list[str] = field(default_factory=list)
    follow_up_questions: list[str] = field(default_factory=list)

    @property
    def category(self) -> str:
        """A coarse theme for the UI, e.g. 'sad_fear_of_the_future' -> 'anxiety'."""
        tag = self.tag.lower()
        if any(k in tag for k in ("anx", "fear", "worr", "panic", "stress", "overthink", "sleep")):
            return "anxiety"
        if any(k in tag for k in ("ocd", "symptom", "intrusive")):
            return "symptoms"
        if any(k in tag for k in ("lonel", "isolat")):
            return "lonely"
        return tag.split("_", 1)[0]


@dataclass
class Match:
    intent: Intent
    pattern: str
    score: float


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for item in items:
        key = item.strip().lower()
        if item.strip() and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def load_intents(path: Path) -> list[Intent]:
    """Load the dataset, merging entries that share a tag and removing duplicate text."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))

    merged: dict[str, Intent] = {}
    for item in raw:
        tag = item.get("tag", "").strip()
        if not tag:
            continue
        intent = merged.setdefault(tag, Intent(tag=tag))
        for key in ("patterns", "responses", "activities", "follow_up_questions"):
            getattr(intent, key).extend(item.get(key) or [])

    intents = []
    for intent in merged.values():
        for key in ("patterns", "responses", "activities", "follow_up_questions"):
            setattr(intent, key, _dedupe(getattr(intent, key)))
        if intent.patterns and intent.responses:
            intents.append(intent)
    return intents


class _BaseMatcher:
    name = "base"

    def __init__(self, intents: list[Intent], threshold: float):
        self.intents = intents
        self.threshold = threshold
        self.patterns: list[str] = []
        self.owners: list[Intent] = []
        for intent in intents:
            for pattern in intent.patterns:
                self.patterns.append(pattern)
                self.owners.append(intent)

    def _scores(self, text: str) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def best(self, text: str) -> Match:
        scores = self._scores(text)
        idx = int(np.argmax(scores))
        return Match(self.owners[idx], self.patterns[idx], float(scores[idx]))


_CONTRACTIONS = {"i have": "ive", "do not": "dont", "can not": "cant", "cannot": "cant", "is not": "isnt"}


def _tfidf_clean(text: str) -> str:
    text = text.lower().replace("\u2019", "'").replace("`", "'").replace("'", "")
    for long, short in _CONTRACTIONS.items():
        text = re.sub(rf"\b{long}\b", short, text)
    return text


class TfidfMatcher(_BaseMatcher):
    name = "tfidf"

    def __init__(self, intents: list[Intent], threshold: float):
        super().__init__(intents, threshold)
        from sklearn.feature_extraction.text import TfidfVectorizer

        # Word n-grams capture phrasing; character n-grams tolerate typos.
        self._word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode", preprocessor=_tfidf_clean)
        self._char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, preprocessor=_tfidf_clean)
        self._wm = self._word.fit_transform(self.patterns)
        self._cm = self._char.fit_transform(self.patterns)

    def _scores(self, text: str) -> np.ndarray:
        w = (self._word.transform([text]) @ self._wm.T).toarray()[0]
        c = (self._char.transform([text]) @ self._cm.T).toarray()[0]
        return 0.5 * w + 0.5 * c


class MiniLMMatcher(_BaseMatcher):
    name = "minilm"

    def __init__(self, intents: list[Intent], threshold: float, model_name: str, cache_dir: Path):
        super().__init__(intents, threshold)
        from sentence_transformers import SentenceTransformer

        # Use the locally cached model when present: no network round-trips (or rate limits)
        # on every start. Download only the first time.
        try:
            self._model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
        except Exception:
            log.info("Downloading %s (first run only, ~90 MB)...", model_name)
            self._model = SentenceTransformer(model_name, device="cpu")
        self._emb = self._load_or_build(model_name, cache_dir)

    def _load_or_build(self, model_name: str, cache_dir: Path) -> np.ndarray:
        digest = hashlib.sha1(("\n".join(self.patterns) + model_name).encode()).hexdigest()[:16]
        cache_file = cache_dir / f"pattern_embeddings_{digest}.npy"
        if cache_file.is_file():
            log.info("Loaded cached pattern embeddings from %s", cache_file)
            return np.load(cache_file)
        log.info("Encoding %d patterns (first run only)...", len(self.patterns))
        emb = self._model.encode(self.patterns, normalize_embeddings=True, batch_size=64, convert_to_numpy=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, emb)
        return emb

    def _scores(self, text: str) -> np.ndarray:
        q = self._model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
        return self._emb @ q


def build_matcher(intents: list[Intent], settings) -> _BaseMatcher:
    choice = settings.embedder
    if choice in ("auto", "minilm"):
        try:
            return MiniLMMatcher(intents, settings.minilm_threshold, settings.minilm_model, settings.cache_dir)
        except Exception as exc:  # missing package, no internet, etc.
            if choice == "minilm":
                raise
            log.warning("MiniLM unavailable (%s). Falling back to TF-IDF matching.", exc.__class__.__name__)
    return TfidfMatcher(intents, settings.tfidf_threshold)
