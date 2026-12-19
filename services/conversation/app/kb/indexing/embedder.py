from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

MODEL = "intfloat/multilingual-e5-small"


class Embedder(Protocol):
    model: str
    dimensions: int

    def passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def query(self, text: str) -> list[float]: ...


class E5Embedder:
    """Multilingual E5, run locally on the CPU.

    E5 was trained with `passage: ` and `query: ` prefixes, and its vectors are
    only comparable when both are used. The control layer embeds questions with
    the same model and prefix, and checks the model name recorded in `kb_index`.
    """

    def __init__(self, model: str = MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model, device="cpu")
        self.model = model
        dimension = getattr(self._model, "get_embedding_dimension", None) \
            or self._model.get_sentence_embedding_dimension
        self.dimensions = dimension()

    def passages(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode([f"passage: {text}" for text in texts])

    def query(self, text: str) -> list[float]:
        return self._encode([f"query: {text}"])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, batch_size=32, normalize_embeddings=True)
        return [[float(x) for x in vector] for vector in vectors]
