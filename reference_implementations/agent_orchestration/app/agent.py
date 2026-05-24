import re

from langgraph.prebuilt import create_react_agent

from app.config import get_llm
from app.tools.document_search import search_documents
from app.tools.table_query import query_table_data

# Max agent iterations to prevent infinite loops
AGENT_RECURSION_LIMIT = 10

SYSTEM_PROMPT = """You are a helpful assistant that answers questions about PDF documents.

You MUST call at least one tool before answering. Never answer without tool results.

Your tools:
- search_documents: find text, summaries, highlights, narrative content from documents.
- query_table_data: run numerical queries (sum, average, max, min, comparisons) on structured table data.

After getting results from one tool, check if you need the other tool too. For example, if a question asks for predictions or trend analysis, you may need both numerical data AND document context.

Important: In your final answer, just provide the answer directly. Do NOT mention tools, do NOT say you want to call a tool, and do NOT describe your process. Only present the factual answer."""

tools = [search_documents, query_table_data]


def create_agent():
    """Create a LangGraph ReAct agent with document search and table query tools."""
    llm = get_llm()
    agent = create_react_agent(llm, tools, prompt=SYSTEM_PROMPT)
    return agent


def _sanitize_answer(answer: str) -> str:
    """Remove any tool-call hallucinations from the answer text."""
    # Remove JSON-like tool call blocks the model sometimes hallucinates
    answer = re.sub(
        r'\{"name":\s*"(search_documents|query_table_data)".*?\}',
        "",
        answer,
        flags=re.DOTALL,
    )
    # Remove lines that describe calling tools
    lines = answer.split("\n")
    cleaned = [
        line for line in lines
        if not re.search(
            r"(I would like to call|I will call|Tool Call|calling.*tool|call another tool)",
            line,
            re.IGNORECASE,
        )
    ]
    return "\n".join(cleaned).strip()


def run_agent(agent, question: str) -> dict:
    """Run the agent and return answer + metadata."""
    result = agent.invoke(
        {"messages": [("human", question)]},
        config={"recursion_limit": AGENT_RECURSION_LIMIT},
    )

    messages = result["messages"]

    # Extract final answer (last AI message without tool calls)
    answer = ""
    for msg in reversed(messages):
        if msg.type == "ai" and msg.content and not getattr(msg, "tool_calls", []):
            answer = msg.content
            break

    # Determine which tools were used
    tools_used = set()
    tool_results = {}
    for msg in messages:
        if msg.type == "ai" and hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                tools_used.add(tc["name"])
        if msg.type == "tool":
            tool_results[msg.name] = msg.content

    # Guardrail: hallucination check — if no tools were actually called,
    # the answer is unreliable (agent hallucinated instead of using tools)
    if not tools_used:
        answer = (
            "I was unable to retrieve information from the documents to answer "
            "this question. Please try rephrasing your question."
        )

    # Sanitize answer to remove any tool-mention hallucinations
    answer = _sanitize_answer(answer)

    # Infer question type
    if "search_documents" in tools_used and "query_table_data" in tools_used:
        question_type = "hybrid"
    elif "query_table_data" in tools_used:
        question_type = "analytical"
    else:
        question_type = "textual"

    # Extract metadata
    metadata = {"tools_used": list(tools_used)}
    table_result = tool_results.get("query_table_data", "")
    if "SQL Query:" in table_result:
        lines = table_result.split("\n")
        for line in lines:
            if line.startswith("SQL Query:"):
                metadata["sql_query"] = line.replace("SQL Query: ", "")
            elif line.startswith("Result:"):
                metadata["raw_result"] = line.replace("Result: ", "")

    return {
        "answer": answer,
        "question_type": question_type,
        "metadata": metadata,
    }
