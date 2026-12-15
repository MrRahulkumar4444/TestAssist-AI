"""Modular LLM generation providers with Gemini integration and grounded fallback mode."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

from app.core.reranking import RankedChunk
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class GenerationResult:
    """Result returned by an LLM provider or grounded fallback synthesizer."""

    answer: str
    mode: Literal["gemini", "fallback_extractive"]
    error: str | None = None


class BaseLLMProvider(ABC):
    """Abstract interface for pluggable LLM providers."""

    @abstractmethod
    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        query: str,
        ranked_chunks: list[RankedChunk],
    ) -> GenerationResult:
        """Generate an answer grounded in retrieved chunks."""


class GroundedFallbackProvider(BaseLLMProvider):
    """Deterministic, non-hallucinating extractive synthesizer used when no LLM API is active."""

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        query: str,
        ranked_chunks: list[RankedChunk],
    ) -> GenerationResult:
        if not ranked_chunks:
            return GenerationResult(
                answer=(
                    "The current knowledge base does not contain sufficient information "
                    "to answer this question."
                ),
                mode="fallback_extractive",
            )

        query_terms = {
            t
            for t in re.findall(r"[a-z0-9_]+", query.lower())
            if len(t) > 2
        }

        fact_bullets: list[str] = []
        code_snippets: list[str] = []
        citations: list[str] = []
        seen_bullets: set[str] = set()

        for item in ranked_chunks[:3]:
            c = item.chunk
            loc = []
            if c.page_number is not None:
                loc.append(f"Page {c.page_number}")
            if c.section:
                loc.append(f"Section: {c.section}")
            loc_str = ", ".join(loc) if loc else "Document"
            citation = f"`{c.doc_name}` ({loc_str}, relevance {item.final_score:.2f})"
            if citation not in citations:
                citations.append(citation)

            # Extract fenced code blocks if present
            for code_match in re.findall(r"```[\w]*\n.*?```", c.text, flags=re.DOTALL):
                if code_match not in code_snippets and len(code_snippets) < 2:
                    code_snippets.append(code_match)

            # Strip fenced code blocks before picking descriptive sentences
            prose = re.sub(r"```[\w]*\n.*?```", "", c.text, flags=re.DOTALL)
            lines = [ln.strip(" -*#\t") for ln in prose.splitlines() if ln.strip()]
            scored_lines: list[tuple[int, int, str]] = []
            for idx_ln, ln in enumerate(lines):
                if len(ln) < 15:
                    continue
                ln_terms = set(re.findall(r"[a-z0-9_]+", ln.lower()))
                overlap = len(query_terms & ln_terms)
                scored_lines.append((overlap, idx_ln, ln))

            scored_lines.sort(key=lambda item: (item[0], -item[1]), reverse=True)
            picked_indices: list[int] = []
            for overlap, idx_ln, _ in scored_lines[:3]:
                if idx_ln not in picked_indices:
                    picked_indices.append(idx_ln)
                # Include immediate follow-up command/solution lines after headings or labels
                if overlap > 0 and idx_ln + 1 < len(lines) and (idx_ln + 1) not in picked_indices:
                    picked_indices.append(idx_ln + 1)
                if overlap > 0 and idx_ln + 2 < len(lines) and lines[idx_ln].endswith(":"):
                    if (idx_ln + 2) not in picked_indices:
                        picked_indices.append(idx_ln + 2)

            for idx_ln in sorted(picked_indices):
                ln = lines[idx_ln]
                norm_ln = ln.lower()
                if norm_ln not in seen_bullets:
                    seen_bullets.add(norm_ln)
                    fact_bullets.append(f"- {ln} `[Source: {c.doc_name}, {loc_str}]`")
                if len(fact_bullets) >= 8:
                    break

        if not fact_bullets and ranked_chunks:
            top = ranked_chunks[0].chunk
            excerpt = top.text[:350].strip().replace("\n", " ")
            fact_bullets.append(f"- {excerpt} `[Source: {top.doc_name}]`")

        parts = [
            "### Retrieved Facts & Solution (Grounded Extractive Mode)",
            "> *Note: Running in offline grounded fallback mode (no external LLM API key active). "
            "The statements below are extracted directly from your indexed technical documentation.*",
            "",
            "\n".join(fact_bullets),
        ]

        if code_snippets:
            parts.extend(["", "### Relevant Code / Commands from Documentation", *code_snippets])

        parts.extend(["", "### Source References", *[f"- {cit}" for cit in citations]])

        return GenerationResult(
            answer="\n".join(parts),
            mode="fallback_extractive",
        )


class GeminiLLMProvider(BaseLLMProvider):
    """Google Gemini API provider using the official google-genai SDK with safe fallback."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        fallback_provider: BaseLLMProvider | None = None,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.fallback = fallback_provider or GroundedFallbackProvider()
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        query: str,
        ranked_chunks: list[RankedChunk],
    ) -> GenerationResult:
        try:
            from google.genai import types

            client = self._get_client()
            response = client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                ),
            )
            text = (response.text or "").strip()
            if not text:
                raise RuntimeError("Gemini returned an empty response.")
            return GenerationResult(answer=text, mode="gemini")
        except Exception as exc:
            # Never expose raw credentials in error strings
            safe_err = str(exc).replace(self.api_key, "***REDACTED***")
            logger.warning(
                "Gemini generation failed (%s); switching to grounded fallback mode.",
                safe_err,
            )
            fallback_res = self.fallback.generate(
                system_instruction=system_instruction,
                user_prompt=user_prompt,
                query=query,
                ranked_chunks=ranked_chunks,
            )
            fallback_res.error = f"LLM fallback triggered: {safe_err[:160]}"
            return fallback_res


def create_llm_provider(
    *,
    provider_name: str,
    gemini_api_key: str | None,
    gemini_model: str,
    temperature: float,
    max_tokens: int,
) -> BaseLLMProvider:
    """Factory creating the configured LLM provider or grounded fallback."""
    fallback = GroundedFallbackProvider()
    if provider_name == "gemini" and gemini_api_key and gemini_api_key.strip():
        return GeminiLLMProvider(
            api_key=gemini_api_key.strip(),
            model_name=gemini_model,
            temperature=temperature,
            max_tokens=max_tokens,
            fallback_provider=fallback,
        )
    return fallback
