import re
import pandas as pd
from sqlalchemy.orm import Session

from app.schemas.tables import TableData, TableMetadata


def normalize_column_name(name: str) -> str:
    """Convert column name to snake_case: 'Headcount Q3' -> 'headcount_q3'."""
    name = name.strip().lower()
    name = re.sub(r"[^\w\s]", "", name)
    name = re.sub(r"\s+", "_", name)
    return name


def generate_table_name(title: str) -> str:
    """Generate a short table name from the title."""
    # Remove "Table N:" prefix
    title = re.sub(r"^table\s*\d+\s*[:.]?\s*", "", title, flags=re.IGNORECASE)
    name = normalize_column_name(title)
    # Truncate to reasonable length
    return name[:60] if name else "unnamed_table"


def try_parse_numeric(value):
    """Try to convert a string value to a number."""
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        try:
            if "." in cleaned:
                return float(cleaned)
            return int(cleaned)
        except (ValueError, TypeError):
            pass
    return value


def process_tables(tables: list[dict], source_file: str, db: Session):
    """Process extracted tables and store as structured data in the database."""
    if not tables:
        print("  No tables to process")
        return

    for table_info in tables:
        df: pd.DataFrame = table_info["dataframe"]
        title = table_info.get("title", "")
        page_number = table_info.get("page_number")

        if df.empty:
            continue

        # Normalize column names
        original_columns = list(df.columns)
        normalized_columns = [normalize_column_name(col) for col in original_columns]
        df.columns = normalized_columns

        # Generate table name from title
        table_name = generate_table_name(title) if title else f"table_page_{page_number}"

        print(f"  Processing table: '{title}' -> {table_name}")
        print(f"    Columns: {normalized_columns}")
        print(f"    Rows: {len(df)}")

        # Insert each row as JSONB
        for _, row in df.iterrows():
            row_dict = {}
            for col in normalized_columns:
                row_dict[col] = try_parse_numeric(row[col])

            db_row = TableData(
                source_file=source_file,
                table_name=table_name,
                table_title=title,
                row_data=row_dict,
            )
            db.add(db_row)

        # Create table metadata
        description = f"Table '{title}' with columns: {', '.join(normalized_columns)}. Contains {len(df)} rows."
        metadata = TableMetadata(
            source_file=source_file,
            table_name=table_name,
            table_title=title,
            columns=normalized_columns,
            description=description,
        )
        db.add(metadata)

    db.commit()
    print(f"  Stored {len(tables)} tables in database")
