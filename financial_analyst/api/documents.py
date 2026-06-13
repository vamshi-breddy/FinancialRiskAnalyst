from fastapi import APIRouter, UploadFile, File, HTTPException
from services.document_service import save_document, extract_text_from_pdf, chunk_text
from services.embedding_service import store_chunks

# APIRouter is like @RestController in Spring
router = APIRouter(prefix="/documents", tags=["Documents"])

# In-memory store for now (we'll move to ChromaDB in Phase 2)
document_store = {}


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a financial PDF document"""

    # Validate file type
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Validate file size (max 10MB)
    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large. Max 10MB.")

    # Save document
    doc_info = save_document(content, file.filename)

    # Extract text from PDF
    text = extract_text_from_pdf(doc_info["file_path"])

    # Chunk the text
    chunks = chunk_text(text)

    # Store in memory
    document_store[doc_info["doc_id"]] = {
        "doc_id": doc_info["doc_id"],
        "filename": file.filename,
        "total_pages": text.count("--- Page"),
        "total_chunks": len(chunks),
        "chunks": chunks,
        "uploaded_at": str(__import__("datetime").datetime.now())
    }

    store_chunks(doc_info["doc_id"], chunks, file.filename)

    return {
        "message": "Document uploaded successfully",
        "doc_id": doc_info["doc_id"],
        "filename": file.filename,
        "total_chunks": len(chunks),
        "preview": chunks[0][:200] + "..." if chunks else ""
    }


@router.get("/")
def list_documents():
    """List all uploaded documents"""
    return {
        "total": len(document_store),
        "documents": [
            {
                "doc_id": doc["doc_id"],
                "filename": doc["filename"],
                "total_chunks": doc["total_chunks"],
                "uploaded_at": doc["uploaded_at"]
            }
            for doc in document_store.values()
        ]
    }


@router.get("/{doc_id}")
def get_document(doc_id: str):
    """Get document details by ID"""
    if doc_id not in document_store:
        raise HTTPException(status_code=404, detail="Document not found")

    doc = document_store[doc_id]
    return {
        "doc_id": doc["doc_id"],
        "filename": doc["filename"],
        "total_chunks": doc["total_chunks"],
        "uploaded_at": doc["uploaded_at"],
        "sample_chunks": doc["chunks"][:2]  # Return first 2 chunks as preview
    }