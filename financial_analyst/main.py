import sys
import os
sys.path.append(os.path.dirname(__file__))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.documents import router as documents_router
from api.chat import router as chat_router

app = FastAPI(
    title="AI Financial Risk Analyst",
    description="Enterprise RAG system for financial document analysis",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Register routers (like @ComponentScan in Spring)
app.include_router(documents_router)
app.include_router(chat_router)

@app.get("/")
def root():
    return {
        "app": "AI Financial Risk Analyst",
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/health")
def health_check():
    return {"status": "healthy"}