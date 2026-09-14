"""Local TF-IDF text-similarity index, shared by the skill library (5.2.1
dedup) and the experience store (retrieval). Adapted from
``selfcap/experience/embeddings.py``'s ``TextIndex``; kept dependency-light
(scikit-learn only) rather than a hosted embedding model, swappable behind
this same small interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class TextIndex:
    _ids: list[str] = field(default_factory=list)
    _texts: list[str] = field(default_factory=list)
    _vectorizer: TfidfVectorizer | None = None
    _matrix: np.ndarray | None = None
    _dirty: bool = True

    def upsert(self, doc_id: str, text: str) -> None:
        if doc_id in self._ids:
            self._texts[self._ids.index(doc_id)] = text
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
            self._vectorizer, self._matrix, self._dirty = None, None, False
            return
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(self._texts)
        self._dirty = False

    def query(self, text: str, top_k: int = 5) -> list[tuple[str, float]]:
        if self._dirty:
            self._rebuild()
        if self._vectorizer is None or self._matrix is None or not self._ids:
            return []
        query_vec = self._vectorizer.transform([text])
        sims = cosine_similarity(query_vec, self._matrix)[0]
        order = np.argsort(-sims)[:top_k]
        return [(self._ids[i], float(sims[i])) for i in order if sims[i] > 0.0]


__all__ = ["TextIndex"]
