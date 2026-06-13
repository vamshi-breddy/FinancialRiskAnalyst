import os
import PyPDF2
import hashlib
from datetime import datetime

# Directory to store uploaded files
UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


def save_document(file_content: bytes, filename: str) -> dict:
    """Save uploaded file to disk"""

    # Generate unique ID for document (like UUID in Java)
    doc_id = hashlib.md5(f"{filename}{datetime.now()}".encode()).hexdigest()[:8]
    file_path = f"{UPLOAD_DIR}/{doc_id}_{filename}"

    # Save file to disk
    with open(file_path, "wb") as f:
        f.write(file_content)

    return {"doc_id": doc_id, "file_path": file_path, "filename": filename}


def extract_text_from_pdf(file_path: str) -> str:
    """Extract all text from a PDF file"""
    text = ""

    with open(file_path, "rb") as f:
        pdf_reader = PyPDF2.PdfReader(f)
        total_pages = len(pdf_reader.pages)

        for page_num, page in enumerate(pdf_reader.pages):
            text += f"\n--- Page {page_num + 1} of {total_pages} ---\n"
            text += page.extract_text()

    return text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """
    Split text into overlapping chunks for embeddings.
    Like pagination but for AI — each chunk fits in the model's context.
    """
    chunks = []
    words = text.split()

    i = 0
    while i < len(words):
        # Take chunk_size words
        chunk_words = words[i:i + chunk_size]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)

        # Move forward by (chunk_size - overlap) to create overlap
        i += chunk_size - overlap

    return chunks