"""Embeddings module — thin wrapper around MistralAIEmbeddings.

The wrapper enforces presence of MISTRAL_API_KEY (loaded from .env by
python-dotenv) and logs the selected model at boot, so that misconfiguration
fails fast and explicitly.
"""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings

DEFAULT_MODEL = "mistral-embed"

logger = logging.getLogger(__name__)


def get_embeddings(model: str = DEFAULT_MODEL) -> MistralAIEmbeddings:
    """Return a MistralAIEmbeddings instance backed by the Mistral API.

    Reads MISTRAL_API_KEY from the environment (loaded from .env if present).
    Raises RuntimeError with an actionable message if the key is missing.
    """
    load_dotenv()
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError(
            "MISTRAL_API_KEY is missing. Create a .env file at the project root "
            "with: MISTRAL_API_KEY=<your_key>"
        )

    logger.info("Loading Mistral embeddings model: %s", model)
    return MistralAIEmbeddings(model=model, api_key=api_key)
