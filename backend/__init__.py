"""
backend package initialization.
Configures environment flags for Windows PyTorch + FAISS OpenMP runtime coexistence.
"""

import os

# Prevent OpenMP library duplicate initialization conflict on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
