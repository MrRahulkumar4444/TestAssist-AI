"""Prompt engineering templates and context formatting for grounded technical RAG."""

from app.core.reranking import RankedChunk
from app.schemas import ChatTurn

CORE_SYSTEM_INSTRUCTION = (
    "You are a technical support assistant. Answer questions using only the information "
    "provided in the retrieved knowledge context. Do not invent technical facts, commands, "
    "documentation, or solutions. If the retrieved information is insufficient, clearly "
    "state that the answer is not available in the current knowledge base. Provide clear, "
    "structured, beginner-friendly explanations. Include relevant source references whenever possible."
)

RESPONSE_FORMATTING_RULES = """
Response Requirements:
1. Ground every command, API name, error cause, and troubleshooting step strictly in the Retrieved Knowledge Context below.
2. Clearly distinguish between:
   - **Retrieved Facts** (directly stated in the indexed documentation)
   - **Step-by-Step Solution / Guidance** (structured, beginner-friendly steps derived from those facts)
3. Include relevant fenced code blocks (e.g. ```python or ```bash) when present in or directly supported by the context.
4. Cite sources inline using the format `[Source: <doc_name>, <location>]` (e.g. `[Source: pip_guide.md, Section: Installing Packages]` or `[Source: python_errors.pdf, Page 2]`).
5. Use Conversation History ONLY to understand follow-up intent (such as pronouns like "it" or "that error"). Never let prior assistant answers override or add facts not present in the Retrieved Knowledge Context.
6. If the Retrieved Knowledge Context does not contain enough information to answer the question accurately, state explicitly: "The current knowledge base does not contain sufficient information to answer this question." and do not guess.
""".strip()


def format_retrieved_context(ranked_chunks: list[RankedChunk]) -> str:
    """Format ranked chunks with explicit source metadata for prompt injection."""
    blocks: list[str] = []
    for idx, item in enumerate(ranked_chunks, start=1):
        c = item.chunk
        location_parts: list[str] = []
        if c.page_number is not None:
            location_parts.append(f"Page {c.page_number}")
        if c.section:
            location_parts.append(f"Section: {c.section}")
        location = ", ".join(location_parts) if location_parts else "General"
        blocks.append(
            f"[Context {idx} | Source: {c.doc_name} | {location} | Relevance Score: {item.final_score:.2f}]\n"
            f"{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


def format_history(history: list[ChatTurn], max_turns: int = 4) -> str:
    """Format recent conversation turns safely without overriding retrieved context."""
    if not history:
        return "None"
    recent = history[-max_turns:]
    lines = [
        f"{'User' if turn.role == 'user' else 'Assistant'}: {turn.content[:400]}"
        for turn in recent
    ]
    return "\n".join(lines)


def build_rag_prompt(
    *,
    user_query: str,
    ranked_chunks: list[RankedChunk],
    history: list[ChatTurn] | None = None,
) -> tuple[str, str]:
    """Return (system_instruction, user_prompt) ready for the LLM provider."""
    system_instruction = f"{CORE_SYSTEM_INSTRUCTION}\n\n{RESPONSE_FORMATTING_RULES}"
    context_str = format_retrieved_context(ranked_chunks)
    history_str = format_history(history or [])

    user_prompt = (
        f"### Recent Conversation History (for follow-up context only)\n"
        f"{history_str}\n\n"
        f"### Retrieved Knowledge Context\n"
        f"{context_str}\n\n"
        f"### Current User Question\n"
        f"{user_query}\n\n"
        f"Provide a clear, accurate, source-cited answer grounded exclusively in the Retrieved Knowledge Context."
    )
    return system_instruction, user_prompt
