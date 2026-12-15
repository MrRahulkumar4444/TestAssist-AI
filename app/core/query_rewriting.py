"""Technical query rewriting and follow-up coreference enrichment."""

import re

from app.schemas import ChatTurn


class QueryRewriter:
    """Transforms conversational or vague technical questions into search-ready queries."""

    _FILLER_PREFIXES = (
        r"^(hey|hi|hello|please|can you|could you|would you|help me|tell me|"
        r"i want to know|i need help with|explain to me)\s+"
    )
    _ABBREVIATIONS: dict[str, str] = {
        r"\bvenv\b": "venv virtual environment",
        r"\bpip\b": "pip package installer",
        r"\breqs\b": "requirements.txt",
        r"\btraceback\b": "traceback error exception",
        r"\bpkg\b": "package",
        r"\bpkgs\b": "packages",
        r"\bpy\b": "python",
    }
    _FOLLOWUP_MARKERS = re.compile(
        r"\b(it|that|this|those|same error|above|previous|still failing|still doesn't work|fix it)\b",
        re.IGNORECASE,
    )
    _TECH_KEYWORDS = re.compile(
        r"\b([A-Z][A-Za-z0-9]*(?:Error|Exception|Warning)|pip|venv|virtualenv|conda|"
        r"pytest|fastapi|streamlit|chromadb|pandas|numpy|decorator|decorators|"
        r"requirements\.txt|python|module|import|install|syntax|index|key|type|value)\b"
    )

    def rewrite(self, query: str, history: list[ChatTurn] | None = None) -> str:
        """Clean, resolve follow-up context, and expand technical abbreviations."""
        cleaned = " ".join(query.strip().split())
        if not cleaned:
            return ""

        # Strip conversational filler prefixes iteratively
        rewritten = cleaned
        for _ in range(3):
            updated = re.sub(self._FILLER_PREFIXES, "", rewritten, flags=re.IGNORECASE).strip()
            if updated == rewritten or len(updated) < 4:
                break
            rewritten = updated

        # If query looks like a follow-up with pronouns, anchor it with technical terms
        # from the most recent user queries in history (never overriding docs with prior answers)
        if history and self._FOLLOWUP_MARKERS.search(rewritten):
            recent_user_turns = [t.content for t in history if t.role == "user"][-2:]
            context_terms: list[str] = []
            for turn_text in recent_user_turns:
                for match in self._TECH_KEYWORDS.findall(turn_text):
                    if match.lower() not in rewritten.lower() and match not in context_terms:
                        context_terms.append(match)
            if context_terms:
                rewritten = f"{rewritten} ({' '.join(context_terms[:5])})"

        # Expand common technical abbreviations without losing exact tokens
        expanded = rewritten
        for pattern, replacement in self._ABBREVIATIONS.items():
            if re.search(pattern, expanded, flags=re.IGNORECASE):
                # Avoid duplicate expansion if words already exist
                extra_words = [
                    w
                    for w in replacement.split()
                    if w.lower() not in expanded.lower()
                ]
                if extra_words:
                    expanded = f"{expanded} {' '.join(extra_words)}"

        return " ".join(expanded.split())
