"""
Fusion Module for ExpertRAG
Implements concatenation and augmentation fusion modes
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from .retrieval import RetrievalResult


@dataclass
class FusionResult:
    """Result of fusion operation"""
    fused_context: str
    fusion_mode: str
    num_docs: int
    total_length: int
    metadata: Dict


class ContextFuser:
    """Handles different fusion modes for retrieved context"""
    
    def __init__(self, max_context_length: int = 2000):
        self.max_context_length = max_context_length
    
    def fuse_concatenation(self, 
                          query: str, 
                          retrieved_docs: List[RetrievalResult]) -> FusionResult:
        """Simple concatenation fusion mode"""
        if not retrieved_docs:
            return FusionResult(
                fused_context=query,
                fusion_mode="concat",
                num_docs=0,
                total_length=len(query),
                metadata={"truncated": False}
            )
        
        # Start with query
        context_parts = [f"Query: {query}"]
        
        # Add retrieved documents
        context_parts.append("\nRetrieved Context:")
        current_length = len(context_parts[0]) + len(context_parts[1])
        
        docs_added = 0
        truncated = False
        
        for i, doc in enumerate(retrieved_docs):
            doc_text = f"\n[{i+1}] {doc.title}: {doc.snippet}"
            
            if current_length + len(doc_text) > self.max_context_length:
                truncated = True
                break
            
            context_parts.append(doc_text)
            current_length += len(doc_text)
            docs_added += 1
        
        fused_context = "".join(context_parts)
        
        return FusionResult(
            fused_context=fused_context,
            fusion_mode="concat",
            num_docs=docs_added,
            total_length=len(fused_context),
            metadata={
                "truncated": truncated,
                "available_docs": len(retrieved_docs),
                "docs_used": docs_added
            }
        )
    
    def fuse_augmentation(self, 
                         query: str, 
                         retrieved_docs: List[RetrievalResult]) -> FusionResult:
        """Augmentation fusion mode with weighted combination"""
        if not retrieved_docs:
            return self.fuse_concatenation(query, retrieved_docs)
        
        # For this implementation, we'll use a score-weighted approach
        # In a full implementation, this would involve neural fusion modules
        
        # Sort docs by score
        sorted_docs = sorted(retrieved_docs, key=lambda x: x.score, reverse=True)
        
        # Weight docs by normalized scores
        total_score = sum(doc.score for doc in sorted_docs)
        if total_score == 0:
            weights = [1.0 / len(sorted_docs)] * len(sorted_docs)
        else:
            weights = [doc.score / total_score for doc in sorted_docs]
        
        # Create augmented context
        context_parts = [f"Query: {query}"]
        context_parts.append("\nAugmented Context (score-weighted):")
        
        current_length = len(context_parts[0]) + len(context_parts[1])
        docs_added = 0
        truncated = False
        
        for i, (doc, weight) in enumerate(zip(sorted_docs, weights)):
            # Add weight information
            doc_text = f"\n[{i+1}] (weight: {weight:.3f}) {doc.title}: {doc.snippet}"
            
            if current_length + len(doc_text) > self.max_context_length:
                truncated = True
                break
            
            context_parts.append(doc_text)
            current_length += len(doc_text)
            docs_added += 1
        
        fused_context = "".join(context_parts)
        
        return FusionResult(
            fused_context=fused_context,
            fusion_mode="augment",
            num_docs=docs_added,
            total_length=len(fused_context),
            metadata={
                "truncated": truncated,
                "available_docs": len(retrieved_docs),
                "docs_used": docs_added,
                "weights": weights[:docs_added],
                "score_range": {
                    "min": min(doc.score for doc in sorted_docs[:docs_added]) if docs_added > 0 else 0,
                    "max": max(doc.score for doc in sorted_docs[:docs_added]) if docs_added > 0 else 0
                }
            }
        )
    
    def fuse(self, 
             query: str, 
             retrieved_docs: List[RetrievalResult],
             mode: str = "concat") -> FusionResult:
        """Main fusion method with mode selection"""
        if mode == "concat":
            return self.fuse_concatenation(query, retrieved_docs)
        elif mode == "augment":
            return self.fuse_augmentation(query, retrieved_docs)
        else:
            raise ValueError(f"Unknown fusion mode: {mode}. Use 'concat' or 'augment'")


def create_fuser(config: Optional[Dict] = None) -> ContextFuser:
    """Factory function to create context fuser"""
    if config is None:
        config = {}
    
    return ContextFuser(
        max_context_length=config.get("max_context_length", 2000)
    )