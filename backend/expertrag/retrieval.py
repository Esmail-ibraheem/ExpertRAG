"""
Retrieval Module for ExpertRAG
Implements FAISS-based vector retrieval with document management
"""

import os
import json
import faiss
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from sentence_transformers import SentenceTransformer
import hashlib
from pathlib import Path


@dataclass
class Document:
    """Document representation"""
    doc_id: str
    title: str
    text: str
    url: Optional[str] = None
    metadata: Optional[Dict] = None
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict) -> "Document":
        return cls(**data)


@dataclass
class RetrievalResult:
    """Single retrieval result"""
    doc_id: str
    title: str
    text: str
    url: Optional[str]
    score: float
    snippet: str
    
    def to_dict(self) -> Dict:
        """Convert to dictionary with safe float conversion"""
        result = asdict(self)
        # Convert numpy float32 to regular float
        if isinstance(result.get('score'), np.floating):
            result['score'] = float(result['score'])
        return result


class VectorRetriever:
    """FAISS-based vector retrieval system"""
    
    def __init__(self, 
                 model_name: str = "all-MiniLM-L6-v2",
                 index_path: Optional[str] = None,
                 docs_path: Optional[str] = None):
        self.model_name = model_name
        self.encoder = SentenceTransformer(model_name)
        self.embedding_dim = self.encoder.get_sentence_embedding_dimension()
        
        # Initialize FAISS index
        self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product (cosine similarity)
        self.documents: List[Document] = []
        self.doc_id_to_idx: Dict[str, int] = {}
        
        # Load existing index if provided
        if index_path and docs_path:
            self.load_index(index_path, docs_path)
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to the index"""
        if not documents:
            return
        
        # Extract texts for embedding
        texts = [doc.text for doc in documents]
        
        # Generate embeddings
        embeddings = self.encoder.encode(texts, show_progress_bar=True)
        embeddings = embeddings.astype(np.float32)
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add to FAISS index
        start_idx = len(self.documents)
        self.index.add(embeddings)
        
        # Update document storage
        for i, doc in enumerate(documents):
            self.documents.append(doc)
            self.doc_id_to_idx[doc.doc_id] = start_idx + i
    
    def retrieve(self, 
                 query: str, 
                 top_k: int = 5,
                 min_score: float = 0.0) -> List[RetrievalResult]:
        """Retrieve top-k documents for query"""
        if self.index.ntotal == 0:
            return []
        
        # Encode query
        query_embedding = self.encoder.encode([query]).astype(np.float32)
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
        
        # Format results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or score < min_score:
                continue
                
            doc = self.documents[idx]
            snippet = self._generate_snippet(doc.text, query)
            
            result = RetrievalResult(
                doc_id=doc.doc_id,
                title=doc.title,
                text=doc.text,
                url=doc.url,
                score=float(score),
                snippet=snippet
            )
            results.append(result)
        
        return results
    
    def _generate_snippet(self, text: str, query: str, max_length: int = 200) -> str:
        """Generate relevant snippet from document"""
        query_words = set(query.lower().split())
        sentences = text.split('.')
        
        # Find best sentence based on query word overlap
        best_sentence = ""
        best_score = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            sentence_words = set(sentence.lower().split())
            overlap = len(query_words.intersection(sentence_words))
            if overlap > best_score:
                best_score = overlap
                best_sentence = sentence
        
        # Truncate if too long
        if len(best_sentence) > max_length:
            best_sentence = best_sentence[:max_length] + "..."
        
        return best_sentence or text[:max_length] + "..."
    
    def save_index(self, index_path: str, docs_path: str) -> None:
        """Save index and documents to disk"""
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save documents
        docs_data = {
            "documents": [doc.to_dict() for doc in self.documents],
            "doc_id_to_idx": self.doc_id_to_idx,
            "model_name": self.model_name
        }
        
        with open(docs_path, 'w') as f:
            json.dump(docs_data, f, indent=2)
    
    def load_index(self, index_path: str, docs_path: str) -> None:
        """Load index and documents from disk"""
        if not os.path.exists(index_path) or not os.path.exists(docs_path):
            return
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load documents
        with open(docs_path, 'r') as f:
            docs_data = json.load(f)
        
        self.documents = [Document.from_dict(doc_dict) for doc_dict in docs_data["documents"]]
        self.doc_id_to_idx = docs_data["doc_id_to_idx"]
        self.model_name = docs_data.get("model_name", self.model_name)
    
    def get_stats(self) -> Dict:
        """Get retrieval system statistics"""
        return {
            "total_documents": len(self.documents),
            "index_size": self.index.ntotal,
            "embedding_dim": self.embedding_dim,
            "model_name": self.model_name
        }


def create_sample_knowledge_base() -> List[Document]:
    """Create a sample knowledge base for demo purposes"""
    sample_docs = [
        Document(
            doc_id="ai_overview",
            title="Artificial Intelligence Overview",
            text="Artificial Intelligence (AI) refers to the simulation of human intelligence in machines that are programmed to think and learn like humans. AI systems can perform tasks such as visual perception, speech recognition, decision-making, and language translation. The field includes machine learning, deep learning, neural networks, and natural language processing.",
            url="https://example.com/ai-overview"
        ),
        Document(
            doc_id="machine_learning",
            title="Machine Learning Fundamentals",
            text="Machine Learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed. It focuses on the development of algorithms that can access data and use it to learn for themselves. Common types include supervised learning, unsupervised learning, and reinforcement learning.",
            url="https://example.com/ml-fundamentals"
        ),
        Document(
            doc_id="deep_learning",
            title="Deep Learning and Neural Networks",
            text="Deep Learning is a machine learning technique based on artificial neural networks with multiple layers. These deep neural networks can learn complex patterns in large amounts of data. Applications include image recognition, natural language processing, and speech recognition. Popular frameworks include TensorFlow, PyTorch, and Keras.",
            url="https://example.com/deep-learning"
        ),
        Document(
            doc_id="nlp_overview",
            title="Natural Language Processing",
            text="Natural Language Processing (NLP) is a branch of AI that helps computers understand, interpret and manipulate human language. NLP combines computational linguistics with statistical and machine learning models. Applications include chatbots, language translation, sentiment analysis, and text summarization.",
            url="https://example.com/nlp-overview"
        ),
        Document(
            doc_id="transformers",
            title="Transformer Architecture",
            text="The Transformer is a deep learning architecture introduced in 2017 that relies entirely on attention mechanisms. It has revolutionized NLP and led to models like BERT, GPT, and T5. Transformers use self-attention to process sequences in parallel, making them more efficient than previous RNN-based approaches.",
            url="https://example.com/transformers"
        ),
        Document(
            doc_id="rag_systems",
            title="Retrieval-Augmented Generation",
            text="Retrieval-Augmented Generation (RAG) combines parametric knowledge from language models with non-parametric knowledge from external databases. RAG systems first retrieve relevant documents and then generate responses based on both the retrieved context and the model's learned knowledge. This improves factual accuracy and allows for up-to-date information.",
            url="https://example.com/rag-systems"
        )
    ]
    
    return sample_docs


def create_retriever(config: Optional[Dict] = None) -> VectorRetriever:
    """Factory function to create retriever"""
    if config is None:
        config = {}
    
    return VectorRetriever(
        model_name=config.get("model_name", "all-MiniLM-L6-v2"),
        index_path=config.get("index_path"),
        docs_path=config.get("docs_path")
    )