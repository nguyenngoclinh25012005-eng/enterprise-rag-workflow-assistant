"""
Lightweight, transparent Retrieval-Augmented Generation (RAG) Engine.

Implements Markdown section-aware chunking, smoothed TF-IDF vectorization
(unigrams + bigrams), L2 normalization, and Cosine Similarity search using
pure Python standard library so every mathematical step is easy to inspect.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "be", "by", "at", "from", "as", "that", "this", "it",
    "what", "how", "when", "where", "who", "can", "do", "does", "i", "my",
    "we", "our", "you", "your", "please", "tell", "me", "about",
}


@dataclass
class DocumentChunk:
    """Represents a single retrievable section of an internal document."""

    chunk_id: str
    doc_name: str
    section_title: str
    content: str


@dataclass
class RetrievalResult:
    """A retrieved chunk paired with its cosine similarity score."""

    chunk: DocumentChunk
    score: float

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_name": self.chunk.doc_name,
            "section_title": self.chunk.section_title,
            "content": self.chunk.content,
            "score": round(self.score, 4),
        }


def tokenize(text: str) -> List[str]:
    """
    Lowercase tokenizer supporting English & Vietnamese words plus bigrams.
    Bigrams (e.g., 'leave_request', 'part_time') improve phrase precision.
    """
    words = [
        w for w in re.findall(r"[0-9a-zA-ZÀ-ỹ]+", text.lower())
        if w not in STOPWORDS and len(w) > 1
    ]
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


def chunk_markdown_file(file_path: Path) -> List[DocumentChunk]:
    """
    Split a Markdown SOP file by `##` headings so each chunk preserves
    coherent business rules together with document & section titles.
    """
    raw_text = file_path.read_text(encoding="utf-8").strip()
    lines = raw_text.splitlines()

    doc_title = file_path.stem
    current_section = "Overview"
    buffer: List[str] = []
    chunks: List[DocumentChunk] = []
    idx = 1

    def flush_buffer() -> None:
        nonlocal idx
        body = "\n".join(buffer).strip()
        if body:
            full_text = f"{doc_title} - {current_section}\n{body}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{file_path.stem}#{idx}",
                    doc_name=file_path.name,
                    section_title=current_section,
                    content=full_text,
                )
            )
            idx += 1

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            doc_title = stripped.lstrip("# ").strip()
        elif stripped.startswith("## "):
            flush_buffer()
            buffer = []
            current_section = stripped.lstrip("# ").strip()
        elif stripped:
            buffer.append(stripped)

    flush_buffer()
    return chunks


class TfidfVectorRetriever:
    """
    Vector space retriever based on smoothed TF-IDF and Cosine Similarity:
        tf(t, d)  = 1 + ln(count(t, d))
        idf(t)    = ln((1 + N) / (1 + df(t))) + 1
        score(q,d)= dot(norm(q), norm(d))
    """

    def __init__(self) -> None:
        self.chunks: List[DocumentChunk] = []
        self.idf: Dict[str, float] = {}
        self.chunk_vectors: List[Dict[str, float]] = []

    def load_directory(self, kb_dir: Path) -> int:
        """Load and index all `.md` and `.txt` documents in `kb_dir`."""
        loaded_chunks: List[DocumentChunk] = []
        for path in sorted(kb_dir.glob("*")):
            if path.suffix.lower() in {".md", ".txt"} and path.is_file():
                loaded_chunks.extend(chunk_markdown_file(path))
        self.build_index(loaded_chunks)
        return len(self.chunks)

    def build_index(self, chunks: List[DocumentChunk]) -> None:
        """Compute IDF dictionary and L2-normalized TF-IDF vectors."""
        self.chunks = chunks
        n_docs = len(chunks)
        if n_docs == 0:
            self.idf = {}
            self.chunk_vectors = []
            return

        doc_freq: Counter[str] = Counter()
        tokenized_docs: List[List[str]] = []

        for chunk in chunks:
            tokens = tokenize(chunk.content)
            tokenized_docs.append(tokens)
            for unique_token in set(tokens):
                doc_freq[unique_token] += 1

        self.idf = {
            term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for term, df in doc_freq.items()
        }

        self.chunk_vectors = [
            self._vectorize(tokens) for tokens in tokenized_docs
        ]

    def _vectorize(self, tokens: List[str]) -> Dict[str, float]:
        """Convert token list into an L2-normalized sparse TF-IDF vector."""
        counts = Counter(tokens)
        vec: Dict[str, float] = {}
        for term, count in counts.items():
            if term in self.idf:
                tf = 1.0 + math.log(count)
                vec[term] = tf * self.idf[term]

        norm = math.sqrt(sum(val * val for val in vec.values()))
        if norm > 0.0:
            vec = {term: val / norm for term, val in vec.items()}
        return vec

    def retrieve(
        self, query: str, top_k: int = 3, min_score: float = 0.05
    ) -> List[RetrievalResult]:
        """Retrieve top-k chunks ranked by Cosine Similarity."""
        if not self.chunks:
            return []

        query_vec = self._vectorize(tokenize(query))
        if not query_vec:
            return []

        scored: List[Tuple[float, DocumentChunk]] = []
        for chunk, doc_vec in zip(self.chunks, self.chunk_vectors):
            # Dot product of two L2-normalized vectors equals cosine similarity
            cosine_sim = sum(
                weight * doc_vec.get(term, 0.0)
                for term, weight in query_vec.items()
            )
            if cosine_sim >= min_score:
                scored.append((cosine_sim, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievalResult(chunk=chunk, score=score)
            for score, chunk in scored[:top_k]
        ]
