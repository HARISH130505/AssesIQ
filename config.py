"""
Configuration management for AssesIQ.
Loads settings from environment variables with sensible defaults.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application settings loaded from environment."""

    # --- LLM Configuration ---
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))

    # --- Retrieval Configuration ---
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "25"))
    TOP_K_FINAL: int = int(os.getenv("TOP_K_FINAL", "10"))
    SEMANTIC_WEIGHT: float = float(os.getenv("SEMANTIC_WEIGHT", "0.7"))
    KEYWORD_WEIGHT: float = float(os.getenv("KEYWORD_WEIGHT", "0.3"))

    # --- Clarification Configuration ---
    MIN_CONFIDENCE_TO_RECOMMEND: float = float(
        os.getenv("MIN_CONFIDENCE_TO_RECOMMEND", "0.35")
    )
    MAX_CLARIFICATION_TURNS: int = int(os.getenv("MAX_CLARIFICATION_TURNS", "2"))

    # --- Server Configuration ---
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    REQUEST_TIMEOUT: int = int(os.getenv("REQUEST_TIMEOUT", "28"))

    # --- Catalog ---
    CATALOG_PATH: str = os.getenv("CATALOG_PATH", "catalog.json")


settings = Settings()
