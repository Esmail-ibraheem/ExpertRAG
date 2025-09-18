"""
Dynamic Retrieval Gating Module
Implements rule-based and learned gating decisions for ExpertRAG
"""

import re
import math
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from sentence_transformers import SentenceTransformer


@dataclass
class GatingFeatures:
    """Features used for gating decisions"""
    query_length: int
    query_entropy: float
    rare_entity_score: float
    semantic_complexity: float
    query_embedding: np.ndarray


class GatingNetwork:
    """Dynamic retrieval gating with rule-based and learned components"""
    
    def __init__(self, 
                 model_name: str = "all-MiniLM-L6-v2",
                 threshold: float = 0.5):
        self.threshold = threshold
        self.encoder = SentenceTransformer(model_name)
        
        # Rule-based thresholds (tunable)
        self.length_threshold = 50  # chars
        self.entropy_threshold = 3.0
        self.rare_entity_threshold = 0.3
        self.complexity_threshold = 0.4
        
    def extract_features(self, query: str) -> GatingFeatures:
        """Extract features for gating decision"""
        # Query length
        query_length = len(query)
        
        # Query entropy (token-level)
        tokens = query.lower().split()
        if tokens:
            token_freq = {}
            for token in tokens:
                token_freq[token] = token_freq.get(token, 0) + 1
            
            entropy = 0
            total_tokens = len(tokens)
            for freq in token_freq.values():
                p = freq / total_tokens
                entropy -= p * math.log2(p)
        else:
            entropy = 0
        
        # Rare entity score (simple heuristic)
        rare_patterns = [
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',  # Proper nouns
            r'\b\d{4}\b',  # Years
            r'\b[A-Z]{2,}\b',  # Acronyms
        ]
        rare_matches = 0
        for pattern in rare_patterns:
            rare_matches += len(re.findall(pattern, query))
        rare_entity_score = min(rare_matches / max(len(tokens), 1), 1.0)
        
        # Semantic complexity (embedding variance)
        query_embedding = self.encoder.encode([query])[0]
        semantic_complexity = np.std(query_embedding)
        
        return GatingFeatures(
            query_length=query_length,
            query_entropy=entropy,
            rare_entity_score=rare_entity_score,
            semantic_complexity=semantic_complexity,
            query_embedding=query_embedding
        )
    
    def compute_retrieval_probability(self, features: GatingFeatures) -> float:
        """Compute probability of needing retrieval"""
        # Rule-based scoring
        scores = []
        
        # Length score (longer queries more likely to need retrieval)
        length_score = min(features.query_length / 100, 1.0)
        scores.append(length_score * 0.25)
        
        # Entropy score (higher entropy = more complex = more retrieval)
        entropy_score = min(features.query_entropy / 5.0, 1.0)
        scores.append(entropy_score * 0.25)
        
        # Rare entity score (specific entities need retrieval)
        scores.append(features.rare_entity_score * 0.3)
        
        # Semantic complexity score
        complexity_score = min(features.semantic_complexity / 0.5, 1.0)
        scores.append(complexity_score * 0.2)
        
        # Combine scores
        p_retrieve = sum(scores)
        return min(max(p_retrieve, 0.0), 1.0)
    
    def should_retrieve(self, query: str) -> Tuple[bool, float, Dict]:
        """Make retrieval decision with detailed output"""
        features = self.extract_features(query)
        p_retrieve = self.compute_retrieval_probability(features)
        
        decision = p_retrieve >= self.threshold
        
        # Debug info
        debug_info = {
            "features": {
                "query_length": features.query_length,
                "query_entropy": round(features.query_entropy, 3),
                "rare_entity_score": round(features.rare_entity_score, 3),
                "semantic_complexity": round(features.semantic_complexity, 3)
            },
            "probability": round(p_retrieve, 3),
            "threshold": self.threshold,
            "decision": decision
        }
        
        return decision, p_retrieve, debug_info


def create_gating_network(config: Optional[Dict] = None) -> GatingNetwork:
    """Factory function to create gating network"""
    if config is None:
        config = {}
    
    return GatingNetwork(
        model_name=config.get("model_name", "all-MiniLM-L6-v2"),
        threshold=config.get("threshold", 0.5)
    )