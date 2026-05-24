from sqlalchemy import Column, Integer, Text, ARRAY
from sqlalchemy.dialects.postgresql import JSONB
from pgvector.sqlalchemy import Vector

from app.database import Base


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True)
    source_file = Column(Text, nullable=False)
    page_number = Column(Integer)
    chunk_index = Column(Integer)
    content = Column(Text, nullable=False)
    embedding = Column(Vector(384), nullable=False)


class TableData(Base):
    __tablename__ = "table_data"

    id = Column(Integer, primary_key=True)
    source_file = Column(Text, nullable=False)
    table_name = Column(Text, nullable=False)
    table_title = Column(Text)
    row_data = Column(JSONB, nullable=False)


class TableMetadata(Base):
    __tablename__ = "table_metadata"

    id = Column(Integer, primary_key=True)
    source_file = Column(Text, nullable=False)
    table_name = Column(Text, nullable=False)
    table_title = Column(Text)
    columns = Column(ARRAY(Text))
    description = Column(Text)
