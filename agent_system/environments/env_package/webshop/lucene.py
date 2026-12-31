"""Load the local Lucene backend without requiring hosted embeddings."""
import os
from unittest.mock import patch

with patch.dict(os.environ, OPENAI_API_KEY="unused", OPENAI_BASE_URL="http://127.0.0.1:1/v1"):
    from pyserini.search.lucene import LuceneSearcher

__all__ = ["LuceneSearcher"]
