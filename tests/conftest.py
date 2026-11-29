"""
tests/conftest.py
Shared test configuration. Sets environment variables before any test modules are imported.
"""

import os

# Prevent OpenMP conflict between PyTorch and FAISS on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Skip heavy lifespan initialization (RAGPipeline + cross-encoder) during tests
os.environ["TESTING"] = "1"

