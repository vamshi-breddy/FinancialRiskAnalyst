from groq import Groq
from services.embedding_service import search_similar_chunks

client = Groq(api_key="")

SYSTEM_PROMPT = """You are an expert AI Financial Risk Analyst with deep knowledge 
of banking, fraud detection, and financial risk assessment.

You answer questions based ONLY on the financial documents provided as context.
If the answer is not in the context, say "I cannot find this information in the 
uploaded documents."

Always:
- Highlight potential risks in your analysis
- Cite which document your answer comes from
- Be precise with numbers and percentages
- Flag any suspicious patterns you notice
"""


def ask_financial_question(question: str) -> dict:
    """
    Full RAG pipeline:
    1. Search relevant chunks from vector DB
    2. Build prompt with context
    3. Ask LLM
    4. Return answer with sources
    """

    # Step 1 — Retrieve relevant chunks (the R in RAG)
    relevant_chunks = search_similar_chunks(question, n_results=5)

    if not relevant_chunks:
        return {
            "answer": "No documents found. Please upload financial documents first.",
            "sources": []
        }

    # Step 2 — Build context from chunks (the A in RAG)
    context = "\n\n".join([
        f"[From: {chunk['filename']}]\n{chunk['text']}"
        for chunk in relevant_chunks
    ])

    # Step 3 — Build the prompt
    prompt = f"""Based on the following financial documents, answer this question:

QUESTION: {question}

FINANCIAL DOCUMENTS CONTEXT:
{context}

Provide a detailed analysis with risk assessment where relevant."""

    # Step 4 — Call Groq LLM (the G in RAG)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        max_tokens=1024
    )

    answer = response.choices[0].message.content

    # Step 5 — Return answer with sources
    return {
        "answer": answer,
        "sources": [
            {
                "filename": chunk["filename"],
                "similarity_score": round(chunk["similarity_score"], 3),
                "preview": chunk["text"][:150] + "..."
            }
            for chunk in relevant_chunks
        ]
    }