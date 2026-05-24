import logging
import time
import traceback

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.models import QueryRequest, QueryResponse
from app.agent import create_agent, run_agent

logger = logging.getLogger("docqa")

app = FastAPI(title="Document QA System - PDF Q&A System")

# Create agent once at startup
agent = None


@app.on_event("startup")
def startup():
    global agent
    agent = create_agent()


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return user-friendly validation errors without leaking internals."""
    errors = []
    for error in exc.errors():
        field = error.get("loc", ["unknown"])[-1]
        msg = error.get("msg", "Invalid value")
        errors.append(f"{field}: {msg}")
    return JSONResponse(
        status_code=422,
        content={"detail": "; ".join(errors)},
    )


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    start_time = time.time()
    question = request.question

    try:
        logger.info(f"Question: {question}")

        result = run_agent(agent, question)

        elapsed_ms = int((time.time() - start_time) * 1000)
        result["metadata"]["execution_time_ms"] = elapsed_ms

        logger.info(f"Tools used → question_type: {result['question_type']}")

        return QueryResponse(
            question=question,
            question_type=result["question_type"],
            answer=result["answer"],
            metadata=result["metadata"],
        )
    except Exception as e:
        # Log full traceback server-side, return safe message to client
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing your question. Please try again.",
        )
