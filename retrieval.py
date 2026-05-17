"""
Hybrid retrieval system combining semantic search (FAISS) and keyword matching (TF-IDF).
"""

import json
import logging
from typing import List, Dict, Any

import numpy as np
from sentence_transformers import SentenceTransformer

from collections import Counter

from models import CatalogEntry, ExtractedIntent
from config import settings

logger = logging.getLogger(__name__)


class RetrievalSystem:
    def __init__(self):
        self.catalog: List[CatalogEntry] = []
        self.encoder = None
        self.index = None
        self.vectorizer = None
        self.tfidf_matrix = None
        self._initialize()

    def _initialize(self):
        """Load catalog and build indices."""
        try:
            with open(settings.CATALOG_PATH, "r") as f:
                data = json.load(f)
                
            for item in data:
                # Build searchable text representation
                search_text = f"{item['name']} {item['description']} {' '.join(item.get('skills', []))} {' '.join(item.get('keywords', []))}"
                entry = CatalogEntry(
                    **item,
                    search_text=search_text.lower()
                )
                self.catalog.append(entry)
                
            logger.info(f"Loaded {len(self.catalog)} items from catalog.")
            self._build_indices()
        except Exception as e:
            logger.error(f"Failed to initialize retrieval system: {e}")

    def _build_indices(self):
        """Build FAISS and TF-IDF indices."""
        if not self.catalog:
            return
            
        texts = [item.search_text for item in self.catalog]
        
        # 1. Semantic Index (Gemini Embeddings)
        try:
            from google import genai
            from google.genai import types
            
            client = genai.Client(api_key=settings.GEMINI_API_KEY)
            self.encoder = client # Store client as encoder to indicate it's ready
            
            # Use Gemini embedding model
            result = client.models.embed_content(
                model='gemini-embedding-2',
                contents=texts,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
            )
            
            # Extract embeddings from the response
            embeddings = [emb.values for emb in result.embeddings]
            self.index = np.array(embeddings)
            logger.info("Dense embeddings index built successfully using Gemini.")
        except Exception as e:
            logger.error(f"Error building dense index with Gemini: {e}")
            
        # 2. Keyword Index (Simple frequency)
        # We will do term-matching at retrieval time instead
        logger.info("Keyword search will use on-the-fly term matching.")

    def _get_keyword_score(self, query: str, document: str) -> float:
        """Simple keyword matching to replace TF-IDF."""
        query_words = set(query.split())
        if not query_words:
            return 0.0
            
        doc_words = document.split()
        doc_counts = Counter(doc_words)
        
        score = 0.0
        for word in query_words:
            if word in doc_counts:
                # Simple TF weighting
                score += (doc_counts[word] / len(doc_words))
        
        return min(1.0, score * 5.0) # Scale it up slightly

    def retrieve(self, intent: ExtractedIntent) -> List[Dict[str, Any]]:
        """Retrieve top k matches using hybrid search."""
        if not self.catalog:
            return []
            
        query = intent.raw_query
        
        # Add extracted features to query for better matching
        query_parts = [query]
        if intent.role: query_parts.append(intent.role)
        if intent.technical_skills: query_parts.extend(intent.technical_skills)
        if intent.soft_skills: query_parts.extend(intent.soft_skills)
        if intent.needs_personality: query_parts.append("personality behavior traits culture fit")
        if intent.needs_cognitive: query_parts.append("cognitive ability reasoning intelligence")
        
        enhanced_query = " ".join(query_parts).lower()
        
        if not enhanced_query.strip():
            return []

        scores = np.zeros(len(self.catalog))

        # Semantic Search Scores
        if self.index is not None and self.encoder:
            try:
                from google.genai import types
                
                # Use Gemini embedding model for query
                result = self.encoder.models.embed_content(
                    model='gemini-embedding-2',
                    contents=enhanced_query,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
                )
                
                query_emb = np.array([result.embeddings[0].values])
                
                # Compute cosine similarity using numpy
                norms = np.linalg.norm(self.index, axis=1) * np.linalg.norm(query_emb)
                # Avoid division by zero
                norms = np.where(norms == 0, 1e-10, norms)
                sem_sim = np.dot(self.index, query_emb[0]) / norms
                scores += sem_sim * settings.SEMANTIC_WEIGHT
            except Exception as e:
                logger.error(f"Semantic search failed: {e}")

        # Keyword Search Scores
        for idx, item in enumerate(self.catalog):
            kw_score = self._get_keyword_score(enhanced_query, item.search_text)
            scores[idx] += kw_score * settings.KEYWORD_WEIGHT

        # Rank and return top K
        top_indices = scores.argsort()[-settings.TOP_K_RETRIEVAL:][::-1]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                item_dict = self.catalog[idx].model_dump()
                item_dict['_score'] = float(scores[idx])
                results.append(item_dict)
                
        # Return only the top final K
        return results[:settings.TOP_K_FINAL]

retrieval_engine = RetrievalSystem()
