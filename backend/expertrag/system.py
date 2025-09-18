"""
Main ExpertRAG System
Orchestrates gating, retrieval, fusion, and generation
"""

import time
import json
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from .gating import GatingNetwork, create_gating_network
from .retrieval import VectorRetriever, create_retriever, create_sample_knowledge_base
from .fusion import ContextFuser, create_fuser
from .generator import MockGenerator, create_generator


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


@dataclass
class RetrievalStep:
    """Single retrieval step in multi-step process"""
    step_num: int
    subquery: str
    docs: List[Dict]
    decision: Dict
    latency_ms: float


@dataclass 
class ExpertRAGResponse:
    """Complete ExpertRAG response"""
    answer: str
    used_retrieval: bool
    retrieval_probability: float
    fusion_mode: str
    max_steps: int
    steps: List[RetrievalStep]
    citations: List[Dict]
    tokens: int
    latency_ms: float
    confidence: float
    metadata: Dict
    
    def to_dict(self) -> Dict:
        """Convert to dictionary with numpy-safe serialization"""
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            return obj
        
        return convert_numpy(asdict(self))


class ExpertRAGSystem:
    """Main ExpertRAG system orchestrating all components"""
    
    def __init__(self, config: Optional[Dict] = None):
        if config is None:
            config = {}
        
        # Initialize components
        self.gating_network = create_gating_network(config.get("gating", {}))
        self.retriever = create_retriever(config.get("retrieval", {}))
        self.fuser = create_fuser(config.get("fusion", {}))
        self.generator = create_generator(config.get("generator", {}))
        
        # System configuration
        self.max_steps = config.get("max_steps", 2)
        self.default_top_k = config.get("top_k", 5)
        self.default_fusion_mode = config.get("fusion_mode", "concat")
        
        # Initialize with sample knowledge base if empty
        if self.retriever.get_stats()["total_documents"] == 0:
            sample_docs = create_sample_knowledge_base()
            self.retriever.add_documents(sample_docs)
    
    def generate(self,
                 query: str,
                 retrieval_mode: str = "auto",  # "auto", "on", "off"
                 top_k: Optional[int] = None,
                 fusion_mode: Optional[str] = None,
                 max_steps: Optional[int] = None) -> ExpertRAGResponse:
        """Main generation method"""
        
        start_time = time.time()
        
        # Set defaults
        if top_k is None:
            top_k = self.default_top_k
        if fusion_mode is None:
            fusion_mode = self.default_fusion_mode
        if max_steps is None:
            max_steps = self.max_steps
        
        # Initialize response structure
        steps = []
        citations = []
        used_retrieval = False
        retrieval_probability = 0.0
        
        # Step 1: Gating decision
        if retrieval_mode == "auto":
            should_retrieve, prob, gating_debug = self.gating_network.should_retrieve(query)
            retrieval_probability = prob
        elif retrieval_mode == "on":
            should_retrieve = True
            retrieval_probability = 1.0
            gating_debug = {"forced": True, "mode": "always_retrieve"}
        else:  # "off"
            should_retrieve = False
            retrieval_probability = 0.0
            gating_debug = {"forced": True, "mode": "parametric_only"}
        
        # Step 2: Generation with or without retrieval
        if should_retrieve:
            response = self._generate_with_retrieval(
                query, top_k, fusion_mode, max_steps, steps, citations
            )
            used_retrieval = True
        else:
            response = self._generate_parametric(query)
        
        total_latency = (time.time() - start_time) * 1000
        
        # Build final response
        expertrag_response = ExpertRAGResponse(
            answer=response.answer,
            used_retrieval=used_retrieval,
            retrieval_probability=retrieval_probability,
            fusion_mode=fusion_mode,
            max_steps=max_steps,
            steps=steps,
            citations=citations,
            tokens=response.tokens_used,
            latency_ms=total_latency,
            confidence=response.confidence,
            metadata={
                "gating_debug": gating_debug,
                "retrieval_mode": retrieval_mode,
                "generation_metadata": response.metadata,
                "retriever_stats": self.retriever.get_stats()
            }
        )
        
        return expertrag_response
    
    def _generate_parametric(self, query: str):
        """Generate using only parametric knowledge"""
        return self.generator.generate_parametric(query)
    
    def _generate_with_retrieval(self, 
                                query: str, 
                                top_k: int, 
                                fusion_mode: str,
                                max_steps: int,
                                steps: List,
                                citations: List):
        """Generate using retrieval-augmented approach"""
        
        current_query = query
        
        # For now, implement single-step retrieval
        # Multi-step would require more sophisticated query decomposition
        
        step_start = time.time()
        
        # Retrieve documents
        retrieved_docs = self.retriever.retrieve(current_query, top_k)
        
        # Record step
        step = RetrievalStep(
            step_num=1,
            subquery=current_query,
            docs=[{
                "doc_id": doc.doc_id,
                "title": doc.title,
                "url": doc.url,
                "score": doc.score,
                "snippet": doc.snippet
            } for doc in retrieved_docs],
            decision={"retrieved": len(retrieved_docs) > 0},
            latency_ms=(time.time() - step_start) * 1000
        )
        steps.append(step)
        
        # Build citations
        for doc in retrieved_docs:
            citation = {
                "title": doc.title,
                "url": doc.url,
                "snippet": doc.snippet,
                "score": doc.score
            }
            citations.append(citation)
        
        # Fuse context
        fusion_result = self.fuser.fuse(query, retrieved_docs, fusion_mode)
        
        # Generate response
        response = self.generator.generate_with_context(query, fusion_result)
        
        return response
    
    def add_documents(self, documents: List[Dict]) -> Dict:
        """Add documents to the knowledge base"""
        from .retrieval import Document
        
        # Convert dict documents to Document objects
        doc_objects = []
        for doc_dict in documents:
            doc = Document(
                doc_id=doc_dict.get("doc_id", f"doc_{len(self.retriever.documents)}"),
                title=doc_dict.get("title", "Untitled"),
                text=doc_dict.get("text", ""),
                url=doc_dict.get("url"),
                metadata=doc_dict.get("metadata", {})
            )
            doc_objects.append(doc)
        
        # Add to retriever
        initial_count = self.retriever.get_stats()["total_documents"]
        self.retriever.add_documents(doc_objects)
        final_count = self.retriever.get_stats()["total_documents"]
        
        return {
            "added": final_count - initial_count,
            "total": final_count,
            "status": "success"
        }
    
    def get_stats(self) -> Dict:
        """Get system statistics"""
        return {
            "retriever": self.retriever.get_stats(),
            "gating_threshold": self.gating_network.threshold,
            "system_config": {
                "max_steps": self.max_steps,
                "default_top_k": self.default_top_k,
                "default_fusion_mode": self.default_fusion_mode
            }
        }


def create_expertrag_system(config: Optional[Dict] = None) -> ExpertRAGSystem:
    """Factory function to create ExpertRAG system"""
    return ExpertRAGSystem(config)