from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure Hugging Face endpoint fallback for domestic stability
if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


@dataclass
class RAGChunk:
    chunk_id: str
    source_path: str
    source_name: str
    chunk_index: int
    text: str


@dataclass
class RAGSearchResult:
    chunk_id: str
    source_path: str
    source_name: str
    chunk_index: int
    score: float
    text: str


class LangChainRAGStore:
    """
    Local RAG store powered by LangChain architecture.
    
    Components:
    - Text Splitter: RecursiveCharacterTextSplitter (langchain-text-splitters)
    - Embeddings: HuggingFaceEmbeddings (langchain-huggingface, BAAI/bge-small-zh-v1.5)
    - Vector Store: FAISS (langchain-community, persisted locally)
    - Interfaces: Fully backwards-compatible with LocalAI_V3 RAGStore.
    """

    SUPPORTED_EXTENSIONS = {
        ".txt",
        ".md",
        ".markdown",
        ".py",
        ".json",
        ".csv",
        ".log",
        ".pdf",
        ".docx",
    }

    DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"

    def __init__(
        self,
        root_dir: Path,
        knowledge_dir: Path | None = None,
        rag_dir: Path | None = None,
        embedding_model: str | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)

        self.knowledge_dir = (
            Path(knowledge_dir)
            if knowledge_dir is not None
            else self.root_dir / "data" / "knowledge"
        )

        self.rag_dir = (
            Path(rag_dir)
            if rag_dir is not None
            else self.root_dir / "data" / "rag"
        )

        self.faiss_dir = self.rag_dir / "faiss_index"
        self.meta_path = self.rag_dir / "langchain_rag_meta.json"
        self.embedding_model_name = embedding_model or self.DEFAULT_EMBEDDING_MODEL

        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.rag_dir.mkdir(parents=True, exist_ok=True)

        self._embeddings = None
        self._vectorstore = None
        self.is_loaded = False

    @property
    def embeddings(self):
        """Lazy loader for HuggingFaceEmbeddings."""
        if self._embeddings is None:
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError:
                from langchain_community.embeddings import HuggingFaceEmbeddings

            print(f"[LangChainRAG] Loading embeddings model: {self.embedding_model_name} (CPU)")
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    def create_bootstrap_project_profile(self, overwrite: bool = False) -> Path:
        """Create initial project profile knowledge note if not present."""
        path = self.knowledge_dir / "LocalAI_Project_Profile.md"

        if path.exists() and not overwrite:
            return path

        content = """
# LocalAI Project Profile

## Project Name
LocalAI_V3

## Project Path
C:\\Users\\111\\Desktop\\LocalAI_V3

## Project Direction
This project is an edge-native, privacy-preserving, multimodal speech assistant.

## Current Architecture
The system uses a PySide6 desktop UI and a ModelRuntime orchestration layer.

The current pipeline includes:
- VAD automatic voice activity detection
- faster-whisper ASR for speech recognition
- Gemma GGUF through llama.cpp for local language reasoning
- XTTS voice cloning for English spoken output
- Qwen2.5-VL GGUF for image understanding
- Local JSON memory for project and user preferences
- Personality modes
- Emotion engine
- LangChain Local RAG Knowledge Base with FAISS vector store
- English-only response mode for stable XTTS output

## Completed Versions
- V3.1: VAD auto-stop voice input
- V3.2: Personality Mode and Emotion Engine
- V3.3: Local Memory System
- V3.3.1: English-only voice output optimization
- V4.0: Local RAG Knowledge Base (LangChain + FAISS + BGE)

## Technical Stack
- UI: PySide6
- ASR: faster-whisper small.en
- LLM: Gemma GGUF
- Runtime: llama-cpp-python
- TTS: Coqui XTTS v2
- Vision: Qwen2.5-VL GGUF with mmproj
- Memory: local JSON structured memory
- RAG: LangChain + FAISS + BAAI/bge-small-zh-v1.5

## Engineering Bottlenecks
The main bottlenecks are XTTS synthesis time, Gemma prompt length, GPU VRAM limits, Qwen-VL loading and unloading, and RAG context length.

## Recommended Fast Mode
For daily fast voice chat:
- Persona OFF
- Emotion OFF
- Memory OFF
- RAG OFF
- English-only output
- Direct XTTS playback

## Recommended Knowledge Mode
For project, thesis, coursework, or document questions:
- Persona ON
- Memory ON
- RAG ON
- Use Project Engineer or Thesis Assistant mode
""".strip()

        path.write_text(content, encoding="utf-8")
        return path

    def build_index(
        self,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
        **kwargs,
    ) -> dict[str, Any]:
        """
        Build and persist LangChain FAISS vector index from documents in knowledge_dir.
        """
        from langchain_core.documents import Document
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_community.vectorstores import FAISS

        start_time = time.perf_counter()

        raw_docs = self._collect_documents()
        if not raw_docs:
            raise RuntimeError(f"No supported documents found in: {self.knowledge_dir}")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
        )

        all_chunks: list[Document] = []
        chunk_counter = 0

        for file_path, text in raw_docs:
            rel_path = self._relative_path(file_path)
            # Create base document
            base_doc = Document(
                page_content=text,
                metadata={
                    "source_path": rel_path,
                    "source_name": file_path.name,
                },
            )
            splits = text_splitter.split_documents([base_doc])
            for i, split in enumerate(splits):
                chunk_id = f"{rel_path}::chunk_{i}"
                split.metadata["chunk_id"] = chunk_id
                split.metadata["chunk_index"] = i
                all_chunks.append(split)
                chunk_counter += 1

        if not all_chunks:
            raise RuntimeError("Documents were found, but no valid chunks could be created.")

        print(f"[LangChainRAG] Generating embeddings for {len(all_chunks)} chunks...")
        vectorstore = FAISS.from_documents(all_chunks, embedding=self.embeddings)

        # Persist FAISS index
        self.faiss_dir.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(self.faiss_dir))

        self._vectorstore = vectorstore
        self.is_loaded = True

        elapsed = time.perf_counter() - start_time

        meta = {
            "version": "LangChain V4.0 RAG (FAISS + BGE)",
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "backend": "langchain",
            "embedding_model": self.embedding_model_name,
            "knowledge_dir": str(self.knowledge_dir),
            "faiss_index_dir": str(self.faiss_dir),
            "document_count": len(raw_docs),
            "chunk_count": len(all_chunks),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "elapsed_seconds": round(elapsed, 3),
        }

        self.meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return meta

    def load_index(self) -> None:
        """Load persisted FAISS index into memory."""
        if self.is_loaded and self._vectorstore is not None:
            return

        index_file = self.faiss_dir / "index.faiss"
        pkl_file = self.faiss_dir / "index.pkl"

        if not (index_file.exists() and pkl_file.exists()):
            raise FileNotFoundError(
                f"LangChain FAISS index not found at: {self.faiss_dir}. "
                "Run tools/build_langchain_index.py or rag.build_index() first."
            )

        from langchain_community.vectorstores import FAISS

        print(f"[LangChainRAG] Loading FAISS index from: {self.faiss_dir}")
        self._vectorstore = FAISS.load_local(
            str(self.faiss_dir),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        self.is_loaded = True

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.0,
    ) -> list[RAGSearchResult]:
        """
        Search vector database for top_k most similar chunks.
        Normalizes L2 distance to [0, 1] similarity score.
        """
        query = str(query or "").strip()
        if not query:
            return []

        if not self.is_loaded:
            self.load_index()

        if self._vectorstore is None:
            return []

        # FAISS similarity search with score (returns doc and L2 distance)
        docs_and_scores = self._vectorstore.similarity_search_with_score(
            query,
            k=top_k * 2,
        )

        results: list[RAGSearchResult] = []
        for doc, distance in docs_and_scores:
            # Normalized embeddings: cosine similarity ~ 1.0 - distance^2 / 2.0
            # or monotonic mapping: 1.0 / (1.0 + distance)
            sim_score = max(0.0, 1.0 - (float(distance) / 2.0))
            if sim_score < min_score:
                continue

            meta = doc.metadata or {}
            results.append(
                RAGSearchResult(
                    chunk_id=meta.get("chunk_id", "unknown"),
                    source_path=meta.get("source_path", "unknown"),
                    source_name=meta.get("source_name", "unknown"),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=round(sim_score, 4),
                    text=doc.page_content,
                )
            )

            if len(results) >= top_k:
                break

        return results

    def retrieve_context(
        self,
        query: str,
        top_k: int = 3,
        max_chars: int = 1200,
        min_score: float = 0.0,
    ) -> str:
        """
        Retrieve formatted context suitable for injection into LLM system/user prompts.
        """
        results = self.search(query=query, top_k=top_k, min_score=min_score)
        if not results:
            return ""

        context_blocks: list[str] = []
        total_chars = 0

        for r in results:
            block = (
                f"[Document: {r.source_name} | Score: {r.score:.2f}]\n"
                f"{r.text.strip()}"
            )
            if total_chars + len(block) > max_chars and context_blocks:
                break
            context_blocks.append(block)
            total_chars += len(block)

        return "\n\n".join(context_blocks)

    def get_retriever(self, top_k: int = 3):
        """Return native LangChain Retriever for LCEL pipeline usage."""
        if not self.is_loaded:
            self.load_index()
        return self._vectorstore.as_retriever(search_kwargs={"k": top_k})

    def status(self) -> dict[str, Any]:
        """Return system status and metadata."""
        index_exists = (self.faiss_dir / "index.faiss").exists()
        meta = {}
        if self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        return {
            "backend": "langchain",
            "index_exists": index_exists,
            "is_loaded": self.is_loaded,
            "faiss_index_dir": str(self.faiss_dir),
            "chunk_count": meta.get("chunk_count", 0),
            "document_count": meta.get("document_count", 0),
            "embedding_model": self.embedding_model_name,
            "built_at": meta.get("built_at"),
            "elapsed_seconds": meta.get("elapsed_seconds"),
        }

    def _collect_documents(self) -> list[tuple[Path, str]]:
        documents: list[tuple[Path, str]] = []

        if not self.knowledge_dir.exists():
            return documents

        for file_path in sorted(self.knowledge_dir.rglob("*")):
            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                continue

            try:
                text = self._read_file(file_path)
                text = self._clean_text(text)

                if len(text) >= 30:
                    documents.append((file_path, text))

            except Exception as exc:
                print(f"[LangChainRAG] Skipped file: {file_path} | reason: {exc}")

        return documents

    def _read_file(self, file_path: Path) -> str:
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            return self._read_pdf(file_path)

        if suffix == ".docx":
            return self._read_docx(file_path)

        raw = file_path.read_bytes()
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or (len(raw) > 4 and b"\x00" in raw[:100]):
            try:
                return raw.decode("utf-16", errors="ignore")
            except Exception:
                pass

        try:
            return raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                return raw.decode("gbk", errors="ignore")
            except Exception:
                return raw.decode("utf-8", errors="ignore")

    def _read_pdf(self, file_path: Path) -> str:
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(file_path))
            pages = [p.extract_text() or "" for p in reader.pages]
            return "\n".join(pages)
        except Exception:
            try:
                import fitz  # PyMuPDF
                doc = fitz.open(str(file_path))
                return "\n".join([page.get_text() for page in doc])
            except Exception as exc:
                raise RuntimeError(f"Failed to read PDF: {exc}")

    def _read_docx(self, file_path: Path) -> str:
        try:
            from docx import Document
            doc = Document(str(file_path))
            return "\n".join([p.text for p in doc.paragraphs])
        except Exception as exc:
            raise RuntimeError(f"Failed to read DOCX: {exc}")

    def _clean_text(self, text: str) -> str:
        text = str(text or "")
        text = text.replace("\ufeff", "").replace("\x00", "")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        return text.strip()

    def _relative_path(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.root_dir))
        except Exception:
            return str(path)
