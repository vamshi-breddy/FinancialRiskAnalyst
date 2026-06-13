from sentence_transformers import SentenceTransformer
import chromadb

# Load embedding model (downloads once, then cached)
# This converts text → numbers (vectors) so AI can search by meaning
print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded!")

# Initialize ChromaDB (like a database, but for vectors)
chroma_client = chromadb.PersistentClient(path="data/vectordb")


def get_or_create_collection(collection_name: str):
    """Get or create a ChromaDB collection (like a table in SQL)"""
    return chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}  # Use cosine similarity for search
    )


def store_chunks(doc_id: str, chunks: list, filename: str):
    """Convert chunks to embeddings and store in ChromaDB"""
    collection = get_or_create_collection("financial_docs")

    # Generate embeddings for all chunks at once
    print(f"Generating embeddings for {len(chunks)} chunks...")
    embeddings = embedding_model.encode(chunks).tolist()

    # Store in ChromaDB with metadata
    collection.add(
        ids=[f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
        embeddings=embeddings,
        documents=chunks,
        metadatas=[{"doc_id": doc_id, "filename": filename, "chunk_index": i}
                   for i in range(len(chunks))]
    )

    print(f"Stored {len(chunks)} chunks in vector database!")
    return len(chunks)


def search_similar_chunks(query: str, n_results: int = 5) -> list:
    """
    Search for chunks most relevant to the query.
    This is the core of RAG — semantic search!
    """
    collection = get_or_create_collection("financial_docs")

    # Convert query to embedding
    query_embedding = embedding_model.encode([query]).tolist()

    # Search ChromaDB for similar chunks
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results
    )

    # Format results
    chunks = []
    for i, doc in enumerate(results["documents"][0]):
        chunks.append({
            "text": doc,
            "filename": results["metadatas"][0][i]["filename"],
            "doc_id": results["metadatas"][0][i]["doc_id"],
            "similarity_score": 1 - results["distances"][0][i]
        })

    return chunks