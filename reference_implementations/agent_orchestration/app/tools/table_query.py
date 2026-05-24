import re

from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sqlalchemy import text

from app.database import SessionLocal
from app.config import get_llm
from app.schemas.tables import TableMetadata

# Blocked SQL keywords that indicate write/destructive operations
_BLOCKED_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|GRANT|REVOKE|EXEC|EXECUTE|COPY|LOAD)\b",
    re.IGNORECASE,
)

SQL_GENERATION_PROMPT = """You are a SQL expert. Generate a PostgreSQL query to answer the user's question.

The data is stored in a table called `table_data` with these columns:
- table_name (TEXT): identifies which table the row belongs to
- row_data (JSONB): contains the actual data as key-value pairs

Available tables and their JSONB keys:
{table_info}

Important rules:
- Access JSONB fields using: row_data->>'field_name'
- Cast to numeric for calculations: (row_data->>'field_name')::NUMERIC
- Always filter by table_name using WHERE table_name = 'xxx'
- Return only the SQL query, nothing else. No markdown, no explanation.

Question: {question}

SQL:"""


def _validate_sql(sql_query: str) -> str | None:
    """Validate that the SQL query is a safe SELECT statement.
    Returns an error message if unsafe, None if safe."""
    stripped = sql_query.strip().rstrip(";").strip()

    if not stripped.upper().startswith("SELECT"):
        return "Only SELECT queries are allowed."

    if _BLOCKED_SQL_PATTERN.search(stripped):
        return "Query contains blocked operations. Only SELECT queries are allowed."

    if ";" in stripped:
        return "Multiple statements are not allowed."

    return None


@tool
def query_table_data(question: str) -> str:
    """Query structured table data extracted from PDF documents. Use this tool when the question requires
    numerical computations (sum, average, max, min, count), looking up specific values, comparisons,
    or filtering on structured data like headcount, revenue, costs, or customer metrics.
    Input should be the analytical question to answer."""
    db = SessionLocal()
    try:
        # Fetch table metadata
        tables = db.query(TableMetadata).all()
        table_info = "\n".join(
            f"- table_name='{t.table_name}': keys = {t.columns}"
            for t in tables
        )

        if not table_info:
            return "No structured data tables are available."

        llm = get_llm()

        # Generate SQL
        sql_prompt = ChatPromptTemplate.from_template(SQL_GENERATION_PROMPT)
        sql_chain = sql_prompt | llm | StrOutputParser()
        sql_query = sql_chain.invoke({"question": question, "table_info": table_info})
        sql_query = sql_query.strip().strip("`").strip()
        if sql_query.lower().startswith("sql"):
            sql_query = sql_query[3:].strip()

        print(f"  Generated SQL: {sql_query}")

        # Guardrail: validate SQL is a safe SELECT query
        validation_error = _validate_sql(sql_query)
        if validation_error:
            print(f"  SQL blocked: {validation_error}")
            return f"Query was blocked by safety guardrails: {validation_error}"

        # Execute SQL with error handling and retry (read-only transaction)
        for attempt in range(2):
            try:
                result = db.execute(text(sql_query))
                rows = result.fetchall()
                columns = list(result.keys())
                raw_result = [dict(zip(columns, row)) for row in rows]

                output = f"SQL Query: {sql_query}\n"
                output += f"Result: {raw_result}"
                return output
            except Exception as e:
                db.rollback()
                if attempt == 0:
                    fix_prompt = ChatPromptTemplate.from_template(
                        SQL_GENERATION_PROMPT
                        + f"\n\nThe previous query failed with error: {e}\nFix the query."
                    )
                    fix_chain = fix_prompt | llm | StrOutputParser()
                    sql_query = fix_chain.invoke(
                        {"question": question, "table_info": table_info}
                    )
                    sql_query = sql_query.strip().strip("`").strip()
                    if sql_query.lower().startswith("sql"):
                        sql_query = sql_query[3:].strip()

                    # Validate the retried SQL too
                    validation_error = _validate_sql(sql_query)
                    if validation_error:
                        return f"Query was blocked by safety guardrails: {validation_error}"

                    print(f"  Retrying with fixed SQL: {sql_query}")
                else:
                    return "Failed to query table data. Please rephrase your question."
    finally:
        db.close()
