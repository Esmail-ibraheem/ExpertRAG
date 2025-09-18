from fastapi import FastAPI, APIRouter, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.encoders import jsonable_encoder
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
import json
import numpy as np
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uuid
from datetime import datetime

# ExpertRAG imports
from expertrag.system import create_expertrag_system, ExpertRAGSystem


def numpy_to_python(obj):
    """Convert numpy types to Python native types"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: numpy_to_python(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [numpy_to_python(item) for item in obj]
    elif hasattr(obj, '__dict__'):
        return {k: numpy_to_python(v) for k, v in obj.__dict__.items()}
    return obj

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI(title="ExpertRAG API", description="Dynamic Retrieval-Augmented Generation with MoE")

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Initialize ExpertRAG system
expertrag_system: ExpertRAGSystem = create_expertrag_system()

# Define Models
class StatusCheck(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class StatusCheckCreate(BaseModel):
    client_name: str

class ExpertRAGQuery(BaseModel):
    query: str
    retrieval: Optional[str] = "auto"  # "auto", "on", "off"
    top_k: Optional[int] = 5
    fusion: Optional[str] = "concat"  # "concat", "augment"
    max_steps: Optional[int] = 2

class DocumentUpload(BaseModel):
    documents: List[Dict[str, Any]]

class BulkGenerateQuery(BaseModel):
    queries: List[str]
    retrieval: Optional[str] = "auto"
    top_k: Optional[int] = 5
    fusion: Optional[str] = "concat"

# Original routes
@api_router.get("/")
async def root():
    return {"message": "ExpertRAG API - Dynamic RAG with Mixture of Experts"}

@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_dict = input.dict()
    status_obj = StatusCheck(**status_dict)
    _ = await db.status_checks.insert_one(status_obj.dict())
    return status_obj

@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    status_checks = await db.status_checks.find().to_list(1000)
    return [StatusCheck(**status_check) for status_check in status_checks]

# ExpertRAG Routes
@api_router.post("/expertrag/generate")
async def generate_response(query: ExpertRAGQuery):
    """Generate response using ExpertRAG system"""
    try:
        response = expertrag_system.generate(
            query=query.query,
            retrieval_mode=query.retrieval,
            top_k=query.top_k,
            fusion_mode=query.fusion,
            max_steps=query.max_steps
        )
        
        # Convert response to dict and handle numpy types
        response_dict = response.to_dict()
        clean_response = numpy_to_python(response_dict)
        
        return JSONResponse(content=clean_response)
    except Exception as e:
        logger.error(f"Generation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

@api_router.post("/expertrag/bulk-generate")
async def bulk_generate(queries: BulkGenerateQuery):
    """Generate responses for multiple queries"""
    try:
        results = []
        for query in queries.queries:
            response = expertrag_system.generate(
                query=query,
                retrieval_mode=queries.retrieval,
                top_k=queries.top_k,
                fusion_mode=queries.fusion
            )
            results.append(response.to_dict())
        
        return {"results": results, "count": len(results)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Bulk generation failed: {str(e)}")

@api_router.post("/expertrag/index")
async def add_documents(upload: DocumentUpload):
    """Add documents to the knowledge base"""
    try:
        result = expertrag_system.add_documents(upload.documents)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Document indexing failed: {str(e)}")

@api_router.get("/expertrag/stats")
async def get_system_stats():
    """Get system statistics and metrics"""
    try:
        stats = expertrag_system.get_stats()
        clean_stats = numpy_to_python(stats)
        return JSONResponse(content=clean_stats)
    except Exception as e:
        logger.error(f"Stats retrieval failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Stats retrieval failed: {str(e)}")

@api_router.get("/expertrag/demo-queries")
async def get_demo_queries():
    """Get sample queries for demonstration"""
    demo_queries = [
        {
            "query": "What is artificial intelligence?",
            "description": "Basic definition query - should trigger retrieval",
            "expected_retrieval": True
        },
        {
            "query": "Hi there",
            "description": "Simple greeting - should skip retrieval",
            "expected_retrieval": False
        },
        {
            "query": "Explain the difference between machine learning and deep learning",
            "description": "Comparison query - should trigger retrieval",
            "expected_retrieval": True
        },
        {
            "query": "How do neural networks work?",
            "description": "Process explanation - should trigger retrieval",
            "expected_retrieval": True
        },
        {
            "query": "OK",
            "description": "Very short response - should skip retrieval",
            "expected_retrieval": False
        },
        {
            "query": "What are the applications of natural language processing in modern AI systems?",
            "description": "Complex, specific query - should trigger retrieval",
            "expected_retrieval": True
        }
    ]
    return {"demo_queries": demo_queries}

# Dashboard route
@api_router.get("/expertrag/dashboard", response_class=HTMLResponse)
async def get_dashboard():
    """Simple metrics dashboard"""
    stats = expertrag_system.get_stats()
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>ExpertRAG Dashboard</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            .metric {{ background: #f0f0f0; padding: 10px; margin: 10px 0; border-radius: 5px; }}
            .header {{ background: #333; color: white; padding: 20px; text-align: center; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>ExpertRAG System Dashboard</h1>
        </div>
        
        <h2>Retrieval System</h2>
        <div class="metric">
            <strong>Total Documents:</strong> {stats['retriever']['total_documents']}
        </div>
        <div class="metric">
            <strong>Index Size:</strong> {stats['retriever']['index_size']}
        </div>
        <div class="metric">
            <strong>Embedding Model:</strong> {stats['retriever']['model_name']}
        </div>
        <div class="metric">
            <strong>Embedding Dimension:</strong> {stats['retriever']['embedding_dim']}
        </div>
        
        <h2>Gating System</h2>
        <div class="metric">
            <strong>Retrieval Threshold:</strong> {stats['gating_threshold']}
        </div>
        
        <h2>System Configuration</h2>
        <div class="metric">
            <strong>Max Steps:</strong> {stats['system_config']['max_steps']}
        </div>
        <div class="metric">
            <strong>Default Top-K:</strong> {stats['system_config']['default_top_k']}
        </div>
        <div class="metric">
            <strong>Default Fusion Mode:</strong> {stats['system_config']['default_fusion_mode']}
        </div>
        
        <p><a href="/api/expertrag/demo-queries">View Demo Queries</a></p>
    </body>
    </html>
    """
    
    return HTMLResponse(content=html_content)

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("startup")
async def startup_event():
    logger.info("ExpertRAG API starting up...")
    logger.info(f"System stats: {expertrag_system.get_stats()}")

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()