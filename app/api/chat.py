"""Chat and conversational RAG endpoints."""

from fastapi import APIRouter, HTTPException, Request

from app.core.pipeline import RAGPipeline
from app.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/api/chat", tags=["Chat"])


def _get_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


@router.post("", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest, request: Request) -> ChatResponse:
    """Process a technical support query through the RAG pipeline."""
    pipeline = _get_pipeline(request)
    try:
        return pipeline.answer_query(payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG pipeline error: {exc}") from exc


@router.post("/clear/{session_id}")
async def clear_chat_session(session_id: str, request: Request) -> dict[str, str]:
    """Clear stored conversation history for a session."""
    pipeline = _get_pipeline(request)
    pipeline.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}
