"""
backend/config.py
Singleton AppConfig class that loads all YAML configuration files and
environment variables, providing typed property access throughout the app.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# Load .env if present (graceful fallback if python-dotenv not installed)
try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=False)
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML file, returning an empty dict if the file is missing."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return {}
    except yaml.YAMLError as exc:
        print(f"[config] WARNING: could not parse {path}: {exc}")
        return {}


def _nested_get(data: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Traverse nested dict keys, returning *default* if any key is missing."""
    for key in keys:
        if not isinstance(data, dict):
            return default
        data = data.get(key, {})  # type: ignore[assignment]
    return data if data != {} else default


# ---------------------------------------------------------------------------
# AppConfig
# ---------------------------------------------------------------------------

class AppConfig:
    """
    Singleton configuration object.

    Config is merged from four YAML files located in <project_root>/config/:
        app.yaml, models.yaml, retrieval.yaml, prompts.yaml

    Environment variables (or .env) can override the Ollama base URL and
    log level via OLLAMA_BASE_URL and LOG_LEVEL.
    """

    _instance: Optional["AppConfig"] = None

    def __new__(cls) -> "AppConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:  # type: ignore[has-type]
            return
        self._initialized = True

        # Locate project root (two levels up from this file: backend/config.py -> root)
        self._root: Path = Path(__file__).parent.parent
        cfg_dir = self._root / "config"

        self._app = _load_yaml(cfg_dir / "app.yaml")
        self._models = _load_yaml(cfg_dir / "models.yaml")
        self._retrieval = _load_yaml(cfg_dir / "retrieval.yaml")
        self._prompts = _load_yaml(cfg_dir / "prompts.yaml")

    # ------------------------------------------------------------------
    # App settings (config/app.yaml)
    # ------------------------------------------------------------------

    @property
    def chunk_size(self) -> int:
        return int(_nested_get(self._app, "chunk_size", default=800))

    @property
    def chunk_overlap(self) -> int:
        return int(_nested_get(self._app, "chunk_overlap", default=100))

    @property
    def top_k_retrieval(self) -> int:
        return int(_nested_get(self._app, "top_k_retrieval", default=20))

    @property
    def top_n_rerank(self) -> int:
        return int(_nested_get(self._app, "top_n_rerank", default=5))

    @property
    def min_rerank_score(self) -> float:
        return float(_nested_get(self._app, "min_rerank_score", default=0.1))

    @property
    def upload_dir(self) -> Path:
        raw = _nested_get(self._app, "upload_dir", default="data/uploads")
        return self._root / raw

    @property
    def vector_store_dir(self) -> Path:
        raw = _nested_get(self._app, "vector_store_dir", default="data/vector_store")
        return self._root / raw

    @property
    def metadata_dir(self) -> Path:
        raw = _nested_get(self._app, "metadata_dir", default="data/metadata")
        return self._root / raw

    @property
    def max_file_size_mb(self) -> int:
        return int(_nested_get(self._app, "max_file_size_mb", default=50))

    @property
    def allowed_extensions(self) -> List[str]:
        return list(_nested_get(self._app, "allowed_extensions", default=[".pdf"]))

    @property
    def log_level(self) -> str:
        return os.getenv("LOG_LEVEL", _nested_get(self._app, "log_level", default="INFO"))

    # ------------------------------------------------------------------
    # LLM settings (config/models.yaml → llm)
    # ------------------------------------------------------------------

    @property
    def llm_provider(self) -> str:
        return str(_nested_get(self._models, "llm", "provider", default="ollama"))

    @property
    def llm_model(self) -> str:
        return str(_nested_get(self._models, "llm", "model", default="qwen2.5:3b"))

    @property
    def llm_base_url(self) -> str:
        return os.getenv(
            "OLLAMA_BASE_URL",
            _nested_get(self._models, "llm", "base_url", default="http://localhost:11434"),
        )

    @property
    def llm_temperature(self) -> float:
        return float(_nested_get(self._models, "llm", "temperature", default=0.1))

    @property
    def llm_max_tokens(self) -> int:
        return int(_nested_get(self._models, "llm", "max_tokens", default=2048))

    @property
    def llm_timeout(self) -> int:
        return int(_nested_get(self._models, "llm", "timeout", default=120))

    # ------------------------------------------------------------------
    # Embedding settings (config/models.yaml → embedding)
    # ------------------------------------------------------------------

    @property
    def embedding_provider(self) -> str:
        return str(_nested_get(self._models, "embedding", "provider", default="ollama"))

    @property
    def embedding_model(self) -> str:
        return str(_nested_get(self._models, "embedding", "model", default="nomic-embed-text"))

    @property
    def embedding_base_url(self) -> str:
        return os.getenv(
            "OLLAMA_BASE_URL",
            _nested_get(self._models, "embedding", "base_url", default="http://localhost:11434"),
        )

    @property
    def embedding_fallback_provider(self) -> str:
        return str(
            _nested_get(
                self._models, "embedding", "fallback_provider", default="sentence_transformers"
            )
        )

    @property
    def embedding_fallback_model(self) -> str:
        return str(
            _nested_get(
                self._models, "embedding", "fallback_model", default="all-MiniLM-L6-v2"
            )
        )

    @property
    def embedding_dimension(self) -> int:
        return int(_nested_get(self._models, "embedding", "dimension", default=768))

    # ------------------------------------------------------------------
    # Reranker settings (config/models.yaml → reranker)
    # ------------------------------------------------------------------

    @property
    def reranker_model(self) -> str:
        return str(
            _nested_get(
                self._models,
                "reranker",
                "model",
                default="cross-encoder/ms-marco-MiniLM-L-6-v2",
            )
        )

    @property
    def reranker_device(self) -> str:
        return str(_nested_get(self._models, "reranker", "device", default="cpu"))

    @property
    def reranker_batch_size(self) -> int:
        return int(_nested_get(self._models, "reranker", "batch_size", default=16))

    # ------------------------------------------------------------------
    # Retrieval settings (config/retrieval.yaml)
    # ------------------------------------------------------------------

    @property
    def dense_weight(self) -> float:
        return float(_nested_get(self._retrieval, "dense_weight", default=0.6))

    @property
    def sparse_weight(self) -> float:
        return float(_nested_get(self._retrieval, "sparse_weight", default=0.4))

    @property
    def rrf_k(self) -> int:
        return int(_nested_get(self._retrieval, "rrf_k", default=60))

    @property
    def faiss_index_type(self) -> str:
        return str(_nested_get(self._retrieval, "faiss_index_type", default="IndexFlatIP"))

    @property
    def normalize_embeddings(self) -> bool:
        val = _nested_get(self._retrieval, "normalize_embeddings", default=True)
        if isinstance(val, bool):
            return val
        return str(val).lower() in ("true", "1", "yes")

    @property
    def min_relevance_score(self) -> float:
        return float(_nested_get(self._retrieval, "min_relevance_score", default=0.0))

    @property
    def hybrid_search(self) -> bool:
        val = _nested_get(self._retrieval, "hybrid_search", default=True)
        if isinstance(val, bool):
            return val
        return str(val).lower() in ("true", "1", "yes")

    @property
    def reranking_enabled(self) -> bool:
        val = _nested_get(self._retrieval, "reranking_enabled", default=True)
        if isinstance(val, bool):
            return val
        return str(val).lower() in ("true", "1", "yes")

    # ------------------------------------------------------------------
    # Prompt templates (config/prompts.yaml)
    # ------------------------------------------------------------------

    @property
    def system_prompt(self) -> str:
        return str(
            _nested_get(
                self._prompts,
                "system_prompt",
                default=(
                    "You are an enterprise document assistant. "
                    "Answer questions strictly based on the provided document context. "
                    "If the answer is not in the context, say so explicitly. "
                    "Always cite your sources."
                ),
            )
        )

    @property
    def no_context_response(self) -> str:
        return str(
            _nested_get(
                self._prompts,
                "no_context_response",
                default=(
                    "I could not find relevant information in the indexed documents "
                    "to answer your question."
                ),
            )
        )

    @property
    def comparison_prompt(self) -> str:
        return str(
            _nested_get(
                self._prompts,
                "comparison_prompt",
                default=(
                    "Compare and contrast the following information from the documents, "
                    "providing a structured analysis with citations."
                ),
            )
        )

    @property
    def citation_format(self) -> str:
        return str(
            _nested_get(
                self._prompts,
                "citation_format",
                default="[Source: {filename}, Page {page_number}]",
            )
        )

    # ------------------------------------------------------------------
    # Raw dict access (for passing to third-party libraries)
    # ------------------------------------------------------------------

    def as_dict(self) -> Dict[str, Any]:
        """Return a flat dictionary of all resolved config values."""
        return {
            # app
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k_retrieval": self.top_k_retrieval,
            "top_n_rerank": self.top_n_rerank,
            "min_rerank_score": self.min_rerank_score,
            "upload_dir": str(self.upload_dir),
            "vector_store_dir": str(self.vector_store_dir),
            "metadata_dir": str(self.metadata_dir),
            "max_file_size_mb": self.max_file_size_mb,
            "allowed_extensions": self.allowed_extensions,
            "log_level": self.log_level,
            # llm
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "llm_base_url": self.llm_base_url,
            "llm_temperature": self.llm_temperature,
            "llm_max_tokens": self.llm_max_tokens,
            "llm_timeout": self.llm_timeout,
            # embedding
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_base_url": self.embedding_base_url,
            "embedding_fallback_provider": self.embedding_fallback_provider,
            "embedding_fallback_model": self.embedding_fallback_model,
            "embedding_dimension": self.embedding_dimension,
            # reranker
            "reranker_model": self.reranker_model,
            "reranker_device": self.reranker_device,
            "reranker_batch_size": self.reranker_batch_size,
            # retrieval
            "dense_weight": self.dense_weight,
            "sparse_weight": self.sparse_weight,
            "rrf_k": self.rrf_k,
            "faiss_index_type": self.faiss_index_type,
            "normalize_embeddings": self.normalize_embeddings,
            "min_relevance_score": self.min_relevance_score,
            "hybrid_search": self.hybrid_search,
            "reranking_enabled": self.reranking_enabled,
        }

    def __repr__(self) -> str:
        return f"<AppConfig root={self._root}>"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_config() -> AppConfig:
    """Return the singleton AppConfig instance."""
    return AppConfig()
