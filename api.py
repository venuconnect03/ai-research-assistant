import os
import hmac
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel, Field
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import app as research_app


# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)

RESEARCH_API_KEY = os.getenv("RESEARCH_API_KEY")

if not RESEARCH_API_KEY:
    raise ValueError(
        "RESEARCH_API_KEY is missing from the .env file."
    )


# Keep the SQLite checkpointer open while the API runs
@asynccontextmanager
async def lifespan(api: FastAPI):
    with SqliteSaver.from_conn_string(
        "research_checkpoints.sqlite"
    ) as checkpointer:

        api.state.agent = research_app.workflow.compile(
            checkpointer=checkpointer
        )

        yield


# Create FastAPI application
app = FastAPI(
    title="AI Research Assistant API",
    description="Research topics using a LangGraph-powered AI agent.",
    version="1.0.0",
    lifespan=lifespan,
)


# Request models
class ResearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)


class ApprovalRequest(BaseModel):
    decision: Literal["approve", "reject"]


# API key authentication
def verify_api_key(
    api_key: str = Header(..., alias="X-API-Key")
):
    if not hmac.compare_digest(
        api_key,
        RESEARCH_API_KEY
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid API key."
        )


# Format the agent's response
def get_result_response(
    result: dict,
    thread_id: str
) -> dict:

    interruptions = result.get("__interrupt__")

    if interruptions:
        return {
            "status": "awaiting_approval",
            "thread_id": thread_id,
            "approval": [
                interruption.value
                for interruption in interruptions
            ],
        }

    return {
        "status": "completed",
        "thread_id": thread_id,
        "report": result.get("report"),
        "research_evaluation": result.get(
            "research_evaluation"
        ),
        "report_evaluation": result.get(
            "report_evaluation"
        ),
        "citation_check": result.get(
            "citation_check"
        ),
    }


# Public health-check endpoint
@app.get("/")
def home():
    return {
        "message": "AI Research Assistant API is running.",
        "docs": "/docs",
    }


# Start a new research task
@app.post(
    "/research",
    dependencies=[Depends(verify_api_key)]
)
def start_research(request: ResearchRequest):

    try:
        query = research_app.validate_query(
            request.query
        )

        # Create a unique session ID
        thread_id = str(uuid.uuid4())

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        # Execute the LangGraph workflow
        result = app.state.agent.invoke(
            {"query": query},
            config=config,
        )

        return get_result_response(
            result,
            thread_id
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "Research request failed."
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Research failed. "
                "Check the server logs for details."
            ),
        ) from exc


# Approve or reject a research task
@app.post(
    "/research/{thread_id}/approval",
    dependencies=[Depends(verify_api_key)]
)
def handle_approval(
    thread_id: str,
    request: ApprovalRequest
):

    try:
        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        # Retrieve the saved workflow state
        snapshot = app.state.agent.get_state(
            config
        )

        if not snapshot or not snapshot.values:
            raise HTTPException(
                status_code=404,
                detail="Research session not found.",
            )

        if not snapshot.next:
            raise HTTPException(
                status_code=409,
                detail=(
                    "This research session "
                    "is not waiting for approval."
                ),
            )

        # Resume the interrupted workflow
        result = app.state.agent.invoke(
            Command(
                resume={
                    "decision": request.decision
                }
            ),
            config=config,
        )

        return get_result_response(
            result,
            thread_id
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Approval handling failed."
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Could not resume research. "
                "Check the server logs."
            ),
        ) from exc