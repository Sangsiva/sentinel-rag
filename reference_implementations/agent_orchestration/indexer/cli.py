import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()

from app.database import SessionLocal
from indexer.pdf_parser import parse_pdf
from indexer.text_processor import process_texts
from indexer.table_processor import process_tables


def main():
    parser = argparse.ArgumentParser(description="Index a PDF file into the Document QA System system")
    parser.add_argument("pdf_path", help="Path to the PDF file to index")
    args = parser.parse_args()

    pdf_path = args.pdf_path
    if not os.path.exists(pdf_path):
        print(f"Error: File not found: {pdf_path}")
        sys.exit(1)

    source_file = os.path.basename(pdf_path)
    print(f"Indexing: {pdf_path}")

    # Step 1: Parse PDF with Docling
    print("\n[1/3] Parsing PDF with Docling...")
    parsed = parse_pdf(pdf_path)

    # Step 2: Process text chunks
    print("\n[2/3] Processing text chunks...")
    db = SessionLocal()
    try:
        process_texts(parsed["texts"], source_file, db)

        # Step 3: Process tables
        print("\n[3/3] Processing tables...")
        process_tables(parsed["tables"], source_file, db)

        print(f"\nDone! Indexed '{source_file}' successfully.")
    except Exception as e:
        print(f"\nError during indexing: {e}")
        db.rollback()
        sys.exit(1)
    finally:
        db.close()


if __name__ == "__main__":
    main()
