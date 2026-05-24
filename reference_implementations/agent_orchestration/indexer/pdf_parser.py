from docling.document_converter import DocumentConverter


def parse_pdf(pdf_path: str) -> dict:
    """Parse a PDF file using Docling and return text elements and tables."""
    converter = DocumentConverter()
    result = converter.convert(pdf_path)
    doc = result.document

    # Extract text elements
    texts = []
    for item in doc.texts:
        if item.text and item.text.strip():
            page_no = None
            if item.prov:
                page_no = item.prov[0].page_no
            texts.append({
                "text": item.text.strip(),
                "page_number": page_no,
            })

    # Extract tables
    tables = []
    for table in doc.tables:
        table_data = table.export_to_dataframe(doc=doc)

        # Try to get table caption/title
        title = ""
        if hasattr(table, "caption_text"):
            try:
                title = table.caption_text(doc)
            except Exception:
                pass
        if not title and hasattr(table, "text"):
            title = table.text or ""

        page_no = None
        if table.prov:
            page_no = table.prov[0].page_no

        tables.append({
            "dataframe": table_data,
            "title": title,
            "page_number": page_no,
        })

    print(f"  Parsed {len(texts)} text elements and {len(tables)} tables")
    return {"texts": texts, "tables": tables}
