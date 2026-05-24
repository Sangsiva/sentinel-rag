from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.orm import Session

from app.config import get_embeddings
from app.schemas.tables import DocumentChunk


def process_texts(texts: list[dict], source_file: str, db: Session):
    """Chunk text elements, embed them, and store in the database."""
    if not texts:
        print("  No text elements to process")
        return

    # Group consecutive text elements by page to keep related content together
    page_groups = {}
    for item in texts:
        page = item["page_number"] or 0
        if page not in page_groups:
            page_groups[page] = []
        page_groups[page].append(item["text"])

    # Combine each page's text into a single block, then chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " "],
    )

    chunks = []
    for page, page_texts in sorted(page_groups.items()):
        combined = "\n".join(page_texts)
        split_texts = splitter.split_text(combined)
        for text in split_texts:
            chunks.append({
                "content": text,
                "page_number": page,
            })

    print(f"  Created {len(chunks)} text chunks (from {len(page_groups)} pages)")

    # Generate embeddings
    embeddings_model = get_embeddings()
    contents = [c["content"] for c in chunks]
    embeddings = embeddings_model.embed_documents(contents)

    # Store in database
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        db_chunk = DocumentChunk(
            source_file=source_file,
            page_number=chunk["page_number"],
            chunk_index=i,
            content=chunk["content"],
            embedding=embedding,
        )
        db.add(db_chunk)

    db.commit()
    print(f"  Stored {len(chunks)} chunks in database")
