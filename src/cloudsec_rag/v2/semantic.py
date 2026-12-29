"""Offline semantic retrieval. Models are explicitly local and pinned by digest."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .dataset import Note
from .rank import _reciprocal_rank, bm25

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FILES = {
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_model(folder: Path):
    for filename, expected in FILES.items():
        with (folder / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected file contents: {filename}")


class MiniLM:
    def __init__(self, folder: Path):
        verify_model(folder)
        import onnxruntime as ort
        from tokenizers import Tokenizer

        ort.disable_telemetry_events()
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(folder / "onnx/model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        chunks = []
        for start in range(0, len(texts), 24):
            batch = self.tokenizer.encode_batch(texts[start : start + 24])
            ids = np.asarray([x.ids for x in batch], dtype=np.int64)
            attention = np.asarray([x.attention_mask for x in batch], dtype=np.int64)
            hidden = self.session.run(
                ["last_hidden_state"],
                {
                    "input_ids": ids,
                    "attention_mask": attention,
                    "token_type_ids": np.zeros_like(ids),
                },
            )[0]
            mask = attention[:, :, None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
            chunks.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9))
        return np.vstack(chunks)


def passages(note: Note) -> list[str]:
    return re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", note.text)


def corpus_texts(notes: list[Note]):
    return [n.title + "\n" + n.text for n in notes]


def encoder_inputs(notes, questions):
    return corpus_texts(notes) + [s for n in notes for s in passages(n)] + questions


def _key(texts):
    return digest(json.dumps([FILES, texts, "mean-256-v1"], ensure_ascii=False, sort_keys=True))


def embeddings(texts: list[str], *, folder: Path | None = None, cache: Path | None = None):
    key = _key(texts)
    if cache and cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if str(saved["key"]) != key:
                raise ValueError("Embedding cache inputs changed. Use a fresh cache path.")
            matrix = saved["vectors"]
    else:
        if not folder:
            raise ValueError(
                "Encoding requires a local model directory or an existing vector cache"
            )
        matrix = MiniLM(folder).encode(texts)
    if (
        matrix.shape != (len(texts), 384)
        or not np.isfinite(matrix).all()
        or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=0.0001)
    ):
        raise ValueError("Invalid MiniLM cache")
    if cache and not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("xb") as f:
            np.savez_compressed(f, vectors=matrix, key=key)
    return matrix


def unit_range(matrix):
    """Scale within each individual query, independent of other queries in the batch."""
    lo = matrix.min(axis=1, keepdims=True)
    return (matrix - lo) / np.maximum(matrix.max(axis=1, keepdims=True) - lo, 1e-9)


FEATURES = (
    "bm25",
    "word",
    "char",
    "title",
    "dense",
    "sentence",
    "bm25_relative",
    "word_relative",
    "char_relative",
    "dense_relative",
    "sentence_relative",
)


class Index:
    """Precompute document-only TF-IDF matrices once per search process."""

    def __init__(self, notes):
        self.texts = corpus_texts(notes)
        self.fields = {}
        for name, samples, options in (
            (
                "word",
                self.texts,
                {"analyzer": "word", "ngram_range": (1, 2), "stop_words": "english"},
            ),
            ("char", self.texts, {"analyzer": "char_wb", "ngram_range": (3, 5)}),
            ("title", [n.title for n in notes], {"stop_words": "english"}),
        ):
            v = TfidfVectorizer(sublinear_tf=True, **options)
            self.fields[name] = (v, v.fit_transform(samples).T)

    def scores(self, queries):
        out = {"bm25": bm25(self.texts, queries)}
        for name, (vec, docs) in self.fields.items():
            out[name] = (vec.transform(queries) @ docs).toarray()
        title = out.pop("title")
        out["rrf"] = sum(_reciprocal_rank(s) for s in out.values())
        return out, title


def retrieval(
    notes: list[Note], queries: list[str], vectors: np.ndarray, index: Index | None = None
):
    """Only use note and query text. The calling code handles training and scoring labels."""
    starts = np.cumsum([0] + [len(passages(n)) for n in notes])
    size = len(notes)
    pos = size + starts[-1]
    if len(vectors) != pos + len(queries):
        raise ValueError("Mismatched notes, sentences or question embeddings")
    dense = vectors[pos:] @ vectors[:size].T
    per_sentence = vectors[pos:] @ vectors[size:pos].T
    best_sentence = np.maximum.reduceat(per_sentence, starts[:-1], axis=1)
    lexical, title = (index or Index(notes)).scores(queries)
    relative = [
        unit_range(a)
        for a in (lexical["bm25"], lexical["word"], lexical["char"], dense, best_sentence)
    ]
    features = np.stack(
        [lexical["bm25"], lexical["word"], lexical["char"], title, dense, best_sentence, *relative],
        axis=2,
    )
    hybrid = (sum(relative[:3]) / 3 + relative[3]) / 2
    return {**lexical, "dense": dense, "hybrid": hybrid}, features, per_sentence
