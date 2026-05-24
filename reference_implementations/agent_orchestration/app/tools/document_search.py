from langchain_core.tools import tool
from sqlalchemy import text

from app.database import SessionLocal
from app.config import get_embeddings


@tool
def search_documents(query: str) -> str:
    """Search through document text content to find relevant paragraphs, summaries, highlights, and narrative information.
    Use this tool when you need to find descriptive text, context, or qualitative information from the documents.
    Input should be the search query string."""
    db = SessionLocal()
    try:
        embeddings_model = get_embeddings()
        query_embedding = embeddings_model.embed_query(query)

        result = db.execute(
            text("""
                SELECT content, source_file, page_number
                FROM document_chunks
                ORDER BY embedding <=> CAST(:embedding AS vector)
                LIMIT 5
            """),
            {"embedding": str(query_embedding)},
        )
        rows = result.fetchall()

        if not rows:
            return "No relevant documents found."

        output = "Retrieved document excerpts:\n\n"
        for i, row in enumerate(rows, 1):
            output += f"[{i}] (Source: {row.source_file}, Page {row.page_number}):\n{row.content}\n\n"
        return output
    finally:
        db.close()
