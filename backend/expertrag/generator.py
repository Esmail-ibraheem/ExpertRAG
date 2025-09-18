"""
Generator Module for ExpertRAG
Simple mock generator with rule-based responses
"""

import re
import random
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from .fusion import FusionResult


@dataclass
class GenerationResult:
    """Result of text generation"""
    answer: str
    confidence: float
    tokens_used: int
    latency_ms: float
    metadata: Dict


class MockGenerator:
    """Simple rule-based generator for demonstration purposes"""
    
    def __init__(self):
        # Knowledge patterns for different question types
        self.patterns = {
            "definition": {
                "pattern": r"what is|define|explain|describe",
                "templates": [
                    "Based on the context, {concept} is {definition}",
                    "{concept} refers to {definition}",
                    "According to the retrieved information, {concept} can be defined as {definition}"
                ]
            },
            "comparison": {
                "pattern": r"difference between|compare|versus|vs",
                "templates": [
                    "The key differences are: {comparison}",
                    "Comparing these concepts: {comparison}",
                    "Based on the context, the main distinctions are: {comparison}"
                ]
            },
            "how": {
                "pattern": r"how does|how to|how can",
                "templates": [
                    "The process involves: {process}",
                    "Here's how it works: {process}",
                    "Based on the information: {process}"
                ]
            },
            "why": {
                "pattern": r"why is|why does|why do",
                "templates": [
                    "The reason is: {reason}",
                    "This occurs because: {reason}",
                    "According to the context: {reason}"
                ]
            },
            "list": {
                "pattern": r"list|examples|types of|kinds of",
                "templates": [
                    "Examples include: {examples}",
                    "The main types are: {examples}",
                    "Based on the context: {examples}"
                ]
            }
        }
        
        # Fallback responses
        self.fallback_responses = [
            "I don't have enough information to provide a comprehensive answer to your question.",
            "Based on my current knowledge, I cannot provide a detailed response to this query.",
            "This question requires more specific information than what's currently available.",
            "I would need additional context to answer this question accurately."
        ]
        
        # Response with context templates
        self.context_templates = [
            "According to the retrieved documents: {content}",
            "Based on the available information: {content}",
            "The context suggests that: {content}",
            "From the relevant sources: {content}"
        ]
    
    def generate_parametric(self, query: str) -> GenerationResult:
        """Generate response using only parametric knowledge (no retrieval)"""
        import time
        start_time = time.time()
        
        # Simple pattern matching for demo
        query_lower = query.lower()
        
        # Check for AI/ML related queries
        if any(term in query_lower for term in ["ai", "artificial intelligence", "machine learning", "deep learning"]):
            answers = [
                "Artificial Intelligence is a broad field focused on creating systems that can perform tasks requiring human-like intelligence.",
                "Machine Learning is a subset of AI that enables systems to learn from data without explicit programming.",
                "Deep Learning uses neural networks with multiple layers to process complex patterns in data."
            ]
            answer = random.choice(answers)
            confidence = 0.7
        
        elif any(term in query_lower for term in ["python", "programming", "code"]):
            answers = [
                "Python is a high-level programming language known for its simplicity and versatility.",
                "Programming involves writing instructions for computers to execute specific tasks.",
                "Code is a set of instructions written in a programming language."
            ]
            answer = random.choice(answers)
            confidence = 0.6
        
        else:
            answer = random.choice(self.fallback_responses)
            confidence = 0.3
        
        latency_ms = (time.time() - start_time) * 1000
        
        return GenerationResult(
            answer=answer,
            confidence=confidence,
            tokens_used=len(answer.split()),
            latency_ms=latency_ms,
            metadata={"mode": "parametric", "pattern_matched": confidence > 0.5}
        )
    
    def generate_with_context(self, query: str, fusion_result: FusionResult) -> GenerationResult:
        """Generate response using retrieved context"""
        import time
        start_time = time.time()
        
        query_lower = query.lower()
        context = fusion_result.fused_context
        
        # Extract key information from context
        answer = self._extract_answer_from_context(query_lower, context)
        
        # Determine confidence based on context quality
        confidence = self._calculate_confidence(fusion_result)
        
        latency_ms = (time.time() - start_time) * 1000
        
        return GenerationResult(
            answer=answer,
            confidence=confidence,
            tokens_used=len(answer.split()),
            latency_ms=latency_ms,
            metadata={
                "mode": "retrieval-augmented",
                "fusion_mode": fusion_result.fusion_mode,
                "docs_used": fusion_result.num_docs,
                "context_length": fusion_result.total_length
            }
        )
    
    def _extract_answer_from_context(self, query: str, context: str) -> str:
        """Extract answer from retrieved context"""
        # Simple extraction logic
        context_lower = context.lower()
        
        # Look for definition patterns
        if any(term in query for term in ["what is", "define", "explain"]):
            # Try to find definition-like sentences
            sentences = context.split('.')
            for sentence in sentences:
                if any(term in sentence.lower() for term in ["is", "refers to", "defined as"]):
                    return f"Based on the retrieved context: {sentence.strip()}."
        
        # Look for process/how patterns
        elif any(term in query for term in ["how", "process", "work"]):
            sentences = context.split('.')
            for sentence in sentences:
                if any(term in sentence.lower() for term in ["process", "method", "approach", "technique"]):
                    return f"According to the context: {sentence.strip()}."
        
        # Extract first meaningful sentence from context
        sentences = context.split('.')
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 20 and not sentence.startswith("Query:") and not sentence.startswith("Retrieved"):
                return f"Based on the available information: {sentence}."
        
        # Fallback
        return random.choice(self.context_templates).format(
            content="The retrieved documents provide relevant information, but a specific answer extraction requires more sophisticated processing."
        )
    
    def _calculate_confidence(self, fusion_result: FusionResult) -> float:
        """Calculate confidence based on fusion result quality"""
        base_confidence = 0.5
        
        # Boost confidence based on number of docs
        if fusion_result.num_docs > 0:
            base_confidence += min(fusion_result.num_docs * 0.15, 0.3)
        
        # Boost confidence based on context length (more content = more confident)
        if fusion_result.total_length > 200:
            base_confidence += 0.1
        
        # Reduce confidence if truncated
        if fusion_result.metadata.get("truncated", False):
            base_confidence -= 0.1
        
        return min(max(base_confidence, 0.1), 0.95)


def create_generator(config: Optional[Dict] = None) -> MockGenerator:
    """Factory function to create generator"""
    return MockGenerator()