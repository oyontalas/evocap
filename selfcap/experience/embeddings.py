"""Lightweight local text-similarity backend for experience retrieval.

EvolveR retrieves principles from a Milvus vector database, with embeddings
from a (remote or GPU-hosted) embedding model. This project's basic
experiment runs in a sandbox with no GPU and no guaranteed access to an
embedding-model endpoint, so retrieval here is done with a small local
TF-IDF + cosine-similarity index instead (via scikit-learn). It's the same
*role* (semantic-ish nearest-neighbor lookup over natural-language
descriptions) implemented with a dependency-light, fully local backend.

Swap this module out for a real embedding-model/vector-DB client without
touching ``selfcap.experience.manager`` -- it only depends on the
``TextIndex`` interface below.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class TextIndex:
    """A tiny incremental TF-IDF index mapping doc_id -> text."""

    _ids: list[str] = field(default_factory=list)
    _texts: list[str] = field(default_factory=list)
    _vectorizer: TfidfVectorizer | None = None
    _matrix: np.ndarray | None = None
    _dirty: bool = True

    def upsert(self, doc_id: str, text: str) -> None:
        if doc_id in self._ids:
            idx = self._ids.index(doc_id)
            self._texts[idx] = text
        else:
            self._ids.append(doc_id)
            self._texts.append(text)
        self._dirty = True

    def remove(self, doc_id: str) -> None:
        if doc_id in self._ids:
            idx = self._ids.index(doc_id)
            del self._ids[idx]
            del self._texts[idx]
            self._dirty = True

    def _rebuild(self) -> None:
        if not self._texts:
            self._vectorizer = None
            self._matrix = None
            self._dirty = False
            return
        # A fresh TF-IDF fit per rebuild keeps this simple and correct for
        # the small (hundreds, not millions, of principles) scale this
        # project operates at; not intended to scale beyond that.
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(self._texts)
        self._dirty = False

    def query(self, text: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Return up to ``top_k`` ``(doc_id, similarity)`` pairs, best first."""
        if self._dirty:
            self._rebuild()
        if self._vectorizer is None or self._matrix is None or not self._ids:
            return []
        query_vec = self._vectorizer.transform([text])
        sims = cosine_similarity(query_vec, self._matrix)[0]
        order = np.argsort(-sims)[:top_k]
        return [(self._ids[i], float(sims[i])) for i in order if sims[i] > 0.0]

    def similarity(self, text_a: str, text_b: str) -> float:
        vec = TfidfVectorizer(stop_words="english")
        try:
            mat = vec.fit_transform([text_a, text_b])
        except ValueError:
            # Empty vocabulary (e.g. both strings are pure stopwords/empty).
            return 0.0
        return float(cosine_similarity(mat[0], mat[1])[0, 0])


__all__ = ["TextIndex"]
