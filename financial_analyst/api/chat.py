from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from services.rag_service import ask_financial_question

router = APIRouter(prefix="/chat", tags=["Chat"])


# Request model (like a Java DTO)
class QuestionRequest(BaseModel):
    question: str


@router.post("/ask")
def ask_question(request: QuestionRequest):
    """Ask a question about your financial documents"""

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    result = ask_financial_question(request.question)

    return {
        "question": request.question,
        "answer": result["answer"],
        "sources": result["sources"]
    }