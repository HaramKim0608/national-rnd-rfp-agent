"""Hybrid Korean RAG engine supporting categorized knowledge bases (RFP, Trend Reports, Policy Docs)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .document_loader import (
    SUPPORTED_EXTENSIONS,
    LoadedDocument,
    extract_text_from_file,
)
from .schemas import RagReferenceItem, RfpCoreInput


CATEGORY_FOLDERS: Dict[str, str] = {
    "rfp": "rfps",
    "trend": "trends",
    "policy": "policies",
}

CATEGORY_LABELS: Dict[str, str] = {
    "rfp": "기존 RFP",
    "trend": "내부 동향 보고서",
    "policy": "정책·상위계획 자료",
}

# Section heading patterns common in Korean National R&D RFPs, policy plans, and trend reports
_SECTION_HEADING_RE = re.compile(
    r"^(?:"
    r"#{1,4}\s+.+"
    r"|(?:\d{1,2})\.\s+\S.*"
    r"|[가-하]\.\s+\S.*"
    r"|[□■◆●▶▷○]\s*\S.*"
    r"|\[[^\]]{2,30}\]\s*$"
    r")$"
)

_STOPWORDS = frozenset(
    [
        "및", "등", "위한", "대한", "통한", "따른", "기반", "관련", "수행", "추진",
        "개발", "연구", "연구개발", "과제", "사업", "기술", "목표", "내용", "필요",
        "있음", "하여야", "기준", "이상", "이하", "포함", "적용", "활용", "구축",
    ]
)


@dataclass
class RagChunk:
    chunk_id: str
    source_file: str
    file_type: str
    section_title: str
    text: str
    char_count: int
    doc_category: str = "rfp"  # "rfp" | "trend" | "policy"


@dataclass
class IndexedFileRecord:
    file_name: str
    file_type: str
    sha256: str
    chunk_count: int
    doc_category: str = "rfp"


def tokenize_korean_text(text: str) -> List[str]:
    """Extract Korean/English/numeric tokens plus 2-char Korean subwords for compound nouns."""
    raw_tokens = re.findall(r"[가-힣]{2,}|[A-Za-z][A-Za-z0-9_\-\.]{1,}|[0-9]+(?:\.[0-9]+)?%?", text.lower())
    tokens: List[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
        if re.fullmatch(r"[가-힣]{4,}", tok):
            for i in range(len(tok) - 1):
                sub = tok[i : i + 2]
                if sub not in _STOPWORDS:
                    tokens.append(sub)
    return tokens


def char_ngrams(text: str, n: int = 3) -> List[str]:
    """Generate character n-grams over normalized Korean/alphanumeric characters."""
    compact = re.sub(r"[^가-힣a-z0-9]", "", text.lower())
    if len(compact) < n:
        return [compact] if compact else []
    return [compact[i : i + n] for i in range(len(compact) - n + 1)]


def chunk_national_rnd_document(
    doc: LoadedDocument,
    doc_category: str = "rfp",
    max_chunk_chars: int = 700,
    overlap_chars: int = 120,
) -> List[RagChunk]:
    """Split a National R&D document into section-aware overlapping chunks."""
    lines = doc.text.split("\n")
    sections: List[Tuple[str, List[str]]] = []
    current_title = "문서 개요"
    current_lines: List[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if len(stripped) <= 65 and _SECTION_HEADING_RE.match(stripped):
            if current_lines:
                sections.append((current_title, current_lines))
                current_lines = []
            current_title = stripped.lstrip("#□■◆●▶▷○ ").strip()
        else:
            current_lines.append(stripped)

    if current_lines:
        sections.append((current_title, current_lines))

    chunks: List[RagChunk] = []
    chunk_seq = 0
    stem_slug = re.sub(r"[^가-힣A-Za-z0-9_-]", "_", Path(doc.file_name).stem)[:24]

    for sec_title, sec_lines in sections:
        body = "\n".join(sec_lines).strip()
        if not body:
            continue

        if len(body) <= max_chunk_chars:
            chunk_seq += 1
            chunks.append(
                RagChunk(
                    chunk_id="{}-{}-C{:03d}".format(doc_category, stem_slug, chunk_seq),
                    source_file=doc.file_name,
                    file_type=doc.file_type,
                    section_title=sec_title,
                    text=body,
                    char_count=len(body),
                    doc_category=doc_category,
                )
            )
            continue

        buf: List[str] = []
        buf_len = 0
        for ln in sec_lines:
            if buf and buf_len + len(ln) + 1 > max_chunk_chars:
                chunk_text = "\n".join(buf).strip()
                chunk_seq += 1
                chunks.append(
                    RagChunk(
                        chunk_id="{}-{}-C{:03d}".format(doc_category, stem_slug, chunk_seq),
                        source_file=doc.file_name,
                        file_type=doc.file_type,
                        section_title=sec_title,
                        text=chunk_text,
                        char_count=len(chunk_text),
                        doc_category=doc_category,
                    )
                )
                overlap_buf: List[str] = []
                ov_len = 0
                for prev in reversed(buf):
                    if ov_len + len(prev) > overlap_chars and overlap_buf:
                        break
                    overlap_buf.insert(0, prev)
                    ov_len += len(prev) + 1
                buf = overlap_buf
                buf_len = ov_len

            buf.append(ln)
            buf_len += len(ln) + 1

        if buf:
            chunk_text = "\n".join(buf).strip()
            chunk_seq += 1
            chunks.append(
                RagChunk(
                    chunk_id="{}-{}-C{:03d}".format(doc_category, stem_slug, chunk_seq),
                    source_file=doc.file_name,
                    file_type=doc.file_type,
                    section_title=sec_title,
                    text=chunk_text,
                    char_count=len(chunk_text),
                    doc_category=doc_category,
                )
            )

    return chunks


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _infer_category_from_path(path: Path, default_category: str = "rfp") -> str:
    parts = [p.lower() for p in path.parts]
    if "policies" in parts or "policy" in parts:
        return "policy"
    if "trends" in parts or "trend" in parts:
        return "trend"
    if "rfps" in parts or "rfp" in parts:
        return "rfp"
    return default_category


class NationalRndRagStore:
    """Categorized Hybrid Korean BM25 + Char N-gram TF-IDF vector store with JSON persistence."""

    def __init__(self) -> None:
        self.chunks: List[RagChunk] = []
        self.files: Dict[str, IndexedFileRecord] = {}
        self.parse_warnings: List[str] = []

        self._doc_tokens: List[Counter] = []
        self._doc_lengths: List[int] = []
        self._avg_doc_len: float = 1.0
        self._token_df: Counter = Counter()

        self._doc_ngrams: List[Counter] = []
        self._ngram_df: Counter = Counter()

    def clear(self) -> None:
        self.chunks = []
        self.files = {}
        self.parse_warnings = []
        self._rebuild_index_stats()

    def _file_key(self, doc_category: str, file_name: str) -> str:
        return "{}:{}".format(doc_category, file_name)

    def add_document(
        self,
        doc: LoadedDocument,
        sha256: str = "",
        doc_category: str = "rfp",
    ) -> int:
        cat = doc_category if doc_category in CATEGORY_FOLDERS else "rfp"
        new_chunks = chunk_national_rnd_document(doc, doc_category=cat)
        self.chunks = [
            c for c in self.chunks if not (c.source_file == doc.file_name and c.doc_category == cat)
        ]
        self.chunks.extend(new_chunks)
        fkey = self._file_key(cat, doc.file_name)
        self.files[fkey] = IndexedFileRecord(
            file_name=doc.file_name,
            file_type=doc.file_type,
            sha256=sha256,
            chunk_count=len(new_chunks),
            doc_category=cat,
        )
        self._rebuild_index_stats()
        return len(new_chunks)

    def index_directory(
        self,
        docs_dir: Path,
        index_cache_path: Optional[Path] = None,
        default_category: str = "rfp",
    ) -> Dict[str, Any]:
        """Incrementally index all supported documents in docs_dir (auto-detecting rfps/trends/policies subdirs)."""
        docs_dir = Path(docs_dir)
        self.parse_warnings = []

        if index_cache_path and Path(index_cache_path).is_file():
            try:
                self.load_index(Path(index_cache_path))
            except Exception:
                self.clear()

        if not docs_dir.is_dir():
            return {
                "directory": str(docs_dir),
                "total_files": 0,
                "total_chunks": 0,
                "newly_indexed": 0,
                "removed_files": 0,
                "warnings": ["지식베이스 폴더를 찾을 수 없습니다: {}".format(docs_dir)],
            }

        discovered: Dict[str, Tuple[str, Path]] = {}
        for p in sorted(docs_dir.rglob("*")):
            if not p.is_file():
                continue
            if p.name.startswith(".") or p.name.startswith("~$"):
                continue
            if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            cat = _infer_category_from_path(p, default_category=default_category)
            fkey = self._file_key(cat, p.name)
            discovered[fkey] = (cat, p)

        # Prune deleted files
        removed = [fkey for fkey in list(self.files.keys()) if fkey not in discovered]
        for fkey in removed:
            rec = self.files.pop(fkey)
            self.chunks = [
                c for c in self.chunks
                if not (c.source_file == rec.file_name and c.doc_category == rec.doc_category)
            ]

        newly_indexed = 0
        for fkey, (cat, fpath) in discovered.items():
            file_hash = _sha256_file(fpath)
            existing = self.files.get(fkey)
            if existing and existing.sha256 == file_hash:
                continue
            try:
                doc = extract_text_from_file(fpath)
                self.add_document(doc, sha256=file_hash, doc_category=cat)
                newly_indexed += 1
            except Exception as exc:
                self.parse_warnings.append("[{}/{}] {}".format(CATEGORY_LABELS.get(cat, cat), fpath.name, exc))

        self._rebuild_index_stats()

        if index_cache_path:
            self.save_index(Path(index_cache_path))

        return {
            "directory": str(docs_dir),
            "total_files": len(self.files),
            "total_chunks": len(self.chunks),
            "newly_indexed": newly_indexed,
            "removed_files": len(removed),
            "warnings": list(self.parse_warnings),
        }

    def save_index(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "files": {k: asdict(v) for k, v in self.files.items()},
            "chunks": [asdict(c) for c in self.chunks],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_index(self, path: Path) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        loaded_files: Dict[str, IndexedFileRecord] = {}
        for k, v in payload.get("files", {}).items():
            rec = IndexedFileRecord(
                file_name=v["file_name"],
                file_type=v["file_type"],
                sha256=v["sha256"],
                chunk_count=v["chunk_count"],
                doc_category=v.get("doc_category", "rfp"),
            )
            fkey = k if ":" in k else self._file_key(rec.doc_category, rec.file_name)
            loaded_files[fkey] = rec
        self.files = loaded_files

        self.chunks = [
            RagChunk(
                chunk_id=c["chunk_id"],
                source_file=c["source_file"],
                file_type=c["file_type"],
                section_title=c["section_title"],
                text=c["text"],
                char_count=c["char_count"],
                doc_category=c.get("doc_category", "rfp"),
            )
            for c in payload.get("chunks", [])
        ]
        self._rebuild_index_stats()

    def _rebuild_index_stats(self) -> None:
        self._doc_tokens = []
        self._doc_lengths = []
        self._token_df = Counter()
        self._doc_ngrams = []
        self._ngram_df = Counter()

        for ch in self.chunks:
            combined = ch.section_title + " " + ch.text
            toks = tokenize_korean_text(combined)
            t_cnt = Counter(toks)
            self._doc_tokens.append(t_cnt)
            self._doc_lengths.append(len(toks))
            for t in t_cnt.keys():
                self._token_df[t] += 1

            ngs = char_ngrams(combined, n=3)
            ng_cnt = Counter(ngs)
            self._doc_ngrams.append(ng_cnt)
            for ng in ng_cnt.keys():
                self._ngram_df[ng] += 1

        if self._doc_lengths:
            self._avg_doc_len = max(1.0, sum(self._doc_lengths) / float(len(self._doc_lengths)))
        else:
            self._avg_doc_len = 1.0

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.05,
        category: Optional[str] = None,
    ) -> List[RagReferenceItem]:
        """Hybrid BM25 (tokens) + TF-IDF cosine (Korean char 3-grams) search with optional category filter."""
        if not self.chunks or not query.strip():
            return []

        n_docs = len(self.chunks)
        q_tokens = tokenize_korean_text(query)
        q_tok_set = set(q_tokens)
        q_ngrams = Counter(char_ngrams(query, n=3))

        q_ng_weights: Dict[str, float] = {}
        for ng, tf in q_ngrams.items():
            df = self._ngram_df.get(ng, 0)
            if df == 0:
                continue
            idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            q_ng_weights[ng] = (1.0 + math.log(tf)) * idf
        q_ng_norm = math.sqrt(sum(v * v for v in q_ng_weights.values())) or 1.0

        bm25_scores: List[float] = []
        ngram_scores: List[float] = []
        matched_lists: List[List[str]] = []

        k1 = 1.5
        b = 0.75

        for idx, ch in enumerate(self.chunks):
            if category and ch.doc_category != category:
                bm25_scores.append(0.0)
                ngram_scores.append(0.0)
                matched_lists.append([])
                continue

            t_cnt = self._doc_tokens[idx]
            dl = self._doc_lengths[idx]
            bm25 = 0.0
            matched: List[str] = []
            for qt in q_tok_set:
                tf = t_cnt.get(qt, 0)
                if tf == 0:
                    continue
                matched.append(qt)
                df = self._token_df.get(qt, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + k1 * (1.0 - b + b * (dl / self._avg_doc_len))
                bm25 += idf * ((tf * (k1 + 1.0)) / denom)
            bm25_scores.append(bm25)
            matched_lists.append(sorted(matched, key=lambda x: (-len(x), x))[:8])

            d_ng = self._doc_ngrams[idx]
            dot = 0.0
            d_sq = 0.0
            for ng, tf in d_ng.items():
                df = self._ngram_df.get(ng, 1)
                idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
                w = (1.0 + math.log(tf)) * idf
                d_sq += w * w
                if ng in q_ng_weights:
                    dot += w * q_ng_weights[ng]
            cos = dot / ((math.sqrt(d_sq) or 1.0) * q_ng_norm)
            ngram_scores.append(cos)

        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        scored_indices: List[Tuple[float, int]] = []
        for idx, ch in enumerate(self.chunks):
            if category and ch.doc_category != category:
                continue
            norm_bm25 = (bm25_scores[idx] / max_bm25) if max_bm25 > 0 else 0.0
            combined = 0.65 * norm_bm25 + 0.35 * ngram_scores[idx]
            if combined >= min_score and (bm25_scores[idx] > 0 or ngram_scores[idx] > 0.05):
                scored_indices.append((combined, idx))

        scored_indices.sort(key=lambda x: x[0], reverse=True)

        results: List[RagReferenceItem] = []
        for score, idx in scored_indices[:top_k]:
            ch = self.chunks[idx]
            excerpt = ch.text if len(ch.text) <= 420 else ch.text[:420].rstrip() + "..."
            results.append(
                RagReferenceItem(
                    chunk_id=ch.chunk_id,
                    source_file=ch.source_file,
                    file_type=ch.file_type,
                    section_title=ch.section_title,
                    score=round(score, 3),
                    excerpt=excerpt,
                    matched_terms=matched_lists[idx],
                    doc_category=ch.doc_category,
                )
            )
        return results

    def retrieve_for_input(
        self,
        core_input: RfpCoreInput,
        top_k: int = 5,
    ) -> List[RagReferenceItem]:
        """Category-aware balanced retrieval across RFPs, Trend Reports, and Policy Docs.

        Ensures top relevant chunks from uploaded policy docs and internal trend reports
        are surfaced alongside precedent RFPs, plus sibling '특기사항' expansion on the top RFP.
        """
        query_parts = [
            core_input.tech_field,
            core_input.project_title,
            core_input.program_name,
            core_input.background_and_purpose,
            " ".join(core_input.core_research_topics),
            " ".join(core_input.target_kpis),
            core_input.tech_stack_or_constraints or "",
            "TRL {} TRL {}".format(core_input.trl_start, core_input.trl_end),
        ]
        query = " ".join(p for p in query_parts if p)

        present_categories = {c.doc_category for c in self.chunks}
        hits = self.search(query=query, top_k=top_k)

        # Guarantee representation from uploaded policy & trend reports when relevant matches exist
        if top_k >= 3:
            existing_ids = {h.chunk_id for h in hits}
            for extra_cat in ("policy", "trend"):
                if extra_cat not in present_categories:
                    continue
                if any(h.doc_category == extra_cat for h in hits):
                    continue
                cat_hits = self.search(query=query, top_k=1, min_score=0.06, category=extra_cat)
                if cat_hits and cat_hits[0].chunk_id not in existing_ids:
                    if len(hits) >= top_k:
                        hits[-1] = cat_hits[0]
                    else:
                        hits.append(cat_hits[0])
                    existing_ids.add(cat_hits[0].chunk_id)

        # Parent-document sibling expansion for top RFP's 특기사항
        rfp_hits = [h for h in hits if h.doc_category == "rfp"]
        if rfp_hits and top_k >= 3:
            top_doc = rfp_hits[0].source_file
            existing_ids = {h.chunk_id for h in hits}
            has_special = any(
                "특기" in h.section_title
                for h in hits
                if h.source_file == top_doc and h.doc_category == "rfp"
            )
            if not has_special:
                for ch in self.chunks:
                    if (
                        ch.doc_category == "rfp"
                        and ch.source_file == top_doc
                        and ch.chunk_id not in existing_ids
                        and any(k in ch.section_title for k in ["특기", "보안", "유의", "준수"])
                    ):
                        excerpt = ch.text if len(ch.text) <= 420 else ch.text[:420].rstrip() + "..."
                        sibling = RagReferenceItem(
                            chunk_id=ch.chunk_id,
                            source_file=ch.source_file,
                            file_type=ch.file_type,
                            section_title=ch.section_title + " [선행문서 자동연계]",
                            score=round(max(0.15, hits[-1].score * 0.9), 3),
                            excerpt=excerpt,
                            matched_terms=["선행RFP 특기사항 자동연계"],
                            doc_category="rfp",
                        )
                        # Prefer appending if under top_k, or replacing lowest rfp hit
                        if len(hits) < top_k:
                            hits.append(sibling)
                        else:
                            # Replace last non-policy/non-trend hit if possible
                            replaced = False
                            for i in range(len(hits) - 1, -1, -1):
                                if hits[i].doc_category == "rfp" and i > 0:
                                    hits[i] = sibling
                                    replaced = True
                                    break
                            if not replaced:
                                hits[-1] = sibling
                        break

        return hits

    def summary(self) -> Dict[str, Any]:
        counts = {"rfp": 0, "trend": 0, "policy": 0}
        for rec in self.files.values():
            counts[rec.doc_category] = counts.get(rec.doc_category, 0) + 1
        return {
            "total_files": len(self.files),
            "total_chunks": len(self.chunks),
            "category_counts": counts,
            "files": [
                asdict(f)
                for f in sorted(
                    self.files.values(),
                    key=lambda x: (x.doc_category, x.file_name),
                )
            ],
            "warnings": list(self.parse_warnings),
        }
