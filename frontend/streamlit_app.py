"""TechAssist AI - Modern Streamlit SaaS Dashboard."""

import os
import uuid
from typing import Any

import httpx
import pandas as pd
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

EXAMPLE_QUESTIONS = [
    "How do I install Python packages using pip?",
    "What causes ModuleNotFoundError?",
    "How can I resolve a Python virtual environment issue?",
    "Explain Python decorators with an example.",
    "Why am I getting an IndexError?",
]


def api_request(
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    files: list[tuple[str, tuple[str, bytes, str]]] | None = None,
    params: dict[str, Any] | None = None,
    timeout: float = 45.0,
) -> tuple[bool, Any]:
    """Perform an HTTP request to the FastAPI backend with clean error handling."""
    url = f"{BACKEND_URL}{path}"
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.request(
                method=method,
                url=url,
                json=json_body,
                files=files,
                params=params,
            )
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            return False, f"HTTP {resp.status_code}: {detail}"
        return True, resp.json()
    except httpx.ConnectError:
        return (
            False,
            f"Cannot connect to backend at {BACKEND_URL}. Start FastAPI with: `uvicorn app.main:app --reload`",
        )
    except Exception as exc:
        return False, str(exc)


def inject_theme_css(dark_mode: bool) -> None:
    """Apply cohesive light/dark AI SaaS styling, rounded cards, and subtle animations."""
    if dark_mode:
        bg_main = "#0B1120"
        bg_card = "#111827"
        bg_sidebar = "#0F172A"
        text_primary = "#F3F4F6"
        text_muted = "#9CA3AF"
        border_color = "#1F2937"
        accent = "#3B82F6"
        accent_soft = "rgba(59, 130, 246, 0.14)"
        user_bubble = "#1E293B"
        ai_bubble = "#111827"
    else:
        bg_main = "#F8FAFC"
        bg_card = "#FFFFFF"
        bg_sidebar = "#F1F5F9"
        text_primary = "#0F172A"
        text_muted = "#475569"
        border_color = "#E2E8F0"
        accent = "#2563EB"
        accent_soft = "rgba(37, 99, 235, 0.08)"
        user_bubble = "#EFF6FF"
        ai_bubble = "#FFFFFF"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg_main};
            color: {text_primary};
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {bg_sidebar};
            border-right: 1px solid {border_color};
        }}
        section[data-testid="stSidebar"] * {{
            color: {text_primary};
        }}
        .ta-hero {{
            background: linear-gradient(135deg, {accent_soft}, {bg_card});
            border: 1px solid {border_color};
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }}
        .ta-card {{
            background-color: {bg_card};
            border: 1px solid {border_color};
            border-radius: 14px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.9rem;
        }}
        .ta-kpi {{
            background-color: {bg_card};
            border: 1px solid {border_color};
            border-radius: 14px;
            padding: 1rem 1.15rem;
        }}
        .ta-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {text_muted};
            margin-bottom: 0.25rem;
        }}
        .ta-kpi-val {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {text_primary};
        }}
        .ta-badge {{
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: {accent_soft};
            color: {accent};
            border: 1px solid {border_color};
            margin-right: 0.35rem;
        }}
        .ta-muted {{
            color: {text_muted};
            font-size: 0.86rem;
        }}
        .ta-msg-user {{
            background-color: {user_bubble};
            border: 1px solid {border_color};
            border-radius: 14px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.5rem;
        }}
        .ta-msg-ai {{
            background-color: {ai_bubble};
            border: 1px solid {border_color};
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.5rem;
        }}
        div.stButton > button {{
            border-radius: 10px;
            border: 1px solid {border_color};
            transition: all 0.15s ease;
        }}
        div.stButton > button:hover {{
            border-color: {accent};
            transform: translateY(-1px);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = True
    if "nav_page" not in st.session_state:
        st.session_state.nav_page = "Chat"
    if "sessions" not in st.session_state:
        first_id = f"sess_{uuid.uuid4().hex[:8]}"
        st.session_state.sessions = {
            first_id: {"title": "New Technical Chat", "messages": []}
        }
        st.session_state.active_session_id = first_id
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None
    if "feedback_given" not in st.session_state:
        st.session_state.feedback_given = {}
    if "last_eval_report" not in st.session_state:
        st.session_state.last_eval_report = None


def create_new_chat() -> None:
    new_id = f"sess_{uuid.uuid4().hex[:8]}"
    st.session_state.sessions[new_id] = {
        "title": "New Technical Chat",
        "messages": [],
    }
    st.session_state.active_session_id = new_id
    st.session_state.nav_page = "Chat"


def submit_chat_query(query_text: str) -> None:
    session_id = st.session_state.active_session_id
    session_obj = st.session_state.sessions[session_id]
    messages = session_obj["messages"]

    if session_obj["title"] == "New Technical Chat":
        session_obj["title"] = (
            query_text[:34] + "..." if len(query_text) > 34 else query_text
        )

    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in messages[-6:]
    ]
    messages.append({"role": "user", "content": query_text})

    with st.spinner("Searching documentation & generating grounded response..."):
        ok, data = api_request(
            "POST",
            "/api/chat",
            json_body={
                "query": query_text,
                "session_id": session_id,
                "history": history_payload,
            },
            timeout=60.0,
        )

    if ok:
        messages.append(
            {
                "role": "assistant",
                "content": data["answer"],
                "query_id": data["query_id"],
                "abstained": data["abstained"],
                "abstention_reason": data.get("abstention_reason"),
                "sources": data.get("sources", []),
                "metrics": data.get("metrics", {}),
                "confidence_note": data.get("confidence_note", ""),
            }
        )
    else:
        messages.append(
            {
                "role": "assistant",
                "content": f"**Error:** {data}",
                "query_id": None,
                "abstained": True,
                "sources": [],
                "metrics": {},
            }
        )


def render_sidebar(health_ok: bool, health_data: Any) -> None:
    with st.sidebar:
        st.markdown("## ⚡ TechAssist AI")
        st.markdown(
            '<div class="ta-muted">Domain-Specific Technical Support RAG</div>',
            unsafe_allow_html=True,
        )
        st.write("")

        if st.button("＋ New Chat", use_container_width=True, type="primary"):
            create_new_chat()
            st.rerun()

        st.markdown("---")
        nav_options = ["Chat", "Knowledge Base", "Analytics", "Settings"]
        selected_nav = st.radio(
            "Navigation",
            nav_options,
            index=nav_options.index(st.session_state.nav_page),
            label_visibility="collapsed",
        )
        if selected_nav != st.session_state.nav_page:
            st.session_state.nav_page = selected_nav
            st.rerun()

        st.markdown("---")
        st.markdown("**Chat History**")
        session_items = list(st.session_state.sessions.items())
        for sid, sdata in reversed(session_items):
            is_active = sid == st.session_state.active_session_id
            prefix = "▸ " if is_active else "  "
            if st.button(
                f"{prefix}{sdata['title']}",
                key=f"hist_{sid}",
                use_container_width=True,
            ):
                st.session_state.active_session_id = sid
                st.session_state.nav_page = "Chat"
                st.rerun()

        st.markdown("---")
        dark_toggle = st.toggle("Dark Theme", value=st.session_state.dark_mode)
        if dark_toggle != st.session_state.dark_mode:
            st.session_state.dark_mode = dark_toggle
            st.rerun()

        if health_ok:
            mode_label = (
                "Gemini API"
                if health_data.get("gemini_configured")
                and health_data.get("llm_provider") == "gemini"
                else "Grounded Fallback"
            )
            st.success(
                f"Backend Online · {health_data.get('total_documents', 0)} docs · "
                f"{health_data.get('total_chunks', 0)} chunks\n\nMode: {mode_label}"
            )
        else:
            st.error("Backend Offline")


def render_chat_page() -> None:
    session_id = st.session_state.active_session_id
    session_obj = st.session_state.sessions[session_id]
    messages = session_obj["messages"]

    header_col, clear_col = st.columns([5, 1])
    with header_col:
        st.markdown("### Technical Support Assistant")
    with clear_col:
        if messages and st.button("Clear Chat", use_container_width=True):
            api_request("POST", f"/api/chat/clear/{session_id}")
            session_obj["messages"] = []
            session_obj["title"] = "New Technical Chat"
            st.rerun()

    if not messages:
        st.markdown(
            """
            <div class="ta-hero">
                <h3 style="margin:0 0 0.4rem 0;">Welcome to TechAssist AI</h3>
                <p style="margin:0 0 0.6rem 0;">
                    Ask Python programming, debugging, virtual environment, or package installation questions.
                    Every answer is retrieved from your indexed knowledge base with explicit source citations
                    and automatic abstention when supporting documentation is unavailable.
                </p>
                <span class="ta-badge">Hybrid Search (Dense + BM25)</span>
                <span class="ta-badge">Relevance Reranking</span>
                <span class="ta-badge">Source-Grounded Citations</span>
                <span class="ta-badge">Hallucination Guard</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Suggested Technical Questions")
        cols = st.columns(2)
        for idx, q in enumerate(EXAMPLE_QUESTIONS):
            with cols[idx % 2]:
                if st.button(q, key=f"example_{idx}", use_container_width=True):
                    st.session_state.pending_query = q
                    st.rerun()

        # Recent activity snippet on welcome dashboard
        ok_an, an_data = api_request("GET", "/api/analytics", params={"limit": 5})
        if ok_an and an_data.get("recent_ingestion_activity"):
            st.write("")
            st.markdown("#### Recent Knowledge Base Activity")
            recent_df = pd.DataFrame(an_data["recent_ingestion_activity"])[
                ["timestamp", "filename", "file_type", "status", "chunk_count"]
            ]
            st.dataframe(recent_df, use_container_width=True, hide_index=True)

    # Render conversation history
    for idx, msg in enumerate(messages):
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])
        else:
            with st.chat_message("assistant"):
                st.markdown(msg["content"])

                metrics = msg.get("metrics") or {}
                if metrics:
                    mode_text = metrics.get("llm_mode", "unknown")
                    top_score = metrics.get("top_relevance_score", 0.0)
                    ret_ms = metrics.get("retrieval_time_ms", 0.0)
                    gen_ms = metrics.get("generation_time_ms", 0.0)
                    cache_txt = " · Cache Hit" if metrics.get("cache_hit") else ""
                    st.caption(
                        f"Mode: `{mode_text}` · Top Relevance Score: `{top_score:.2f}` "
                        f"(measures document similarity, not guaranteed accuracy) · "
                        f"Retrieval: `{ret_ms:.1f} ms` · Generation: `{gen_ms:.1f} ms`{cache_txt}"
                    )
                    if metrics.get("rewritten_query"):
                        st.caption(f"Search query: `{metrics['rewritten_query']}`")

                sources = msg.get("sources") or []
                if sources:
                    with st.expander(f"📚 Source References ({len(sources)} retrieved chunks)"):
                        st.info(
                            "Relevance scores indicate semantic/keyword match strength against indexed docs, "
                            "not guaranteed answer accuracy."
                        )
                        for s_idx, src in enumerate(sources, start=1):
                            loc_bits = []
                            if src.get("page_number"):
                                loc_bits.append(f"Page {src['page_number']}")
                            if src.get("section"):
                                loc_bits.append(f"Section: {src['section']}")
                            loc_label = " · ".join(loc_bits) if loc_bits else "General"
                            st.markdown(
                                f"**{s_idx}. `{src['doc_name']}`** ({loc_label}) — "
                                f"Relevance: **{src['similarity_score']:.2f}** "
                                f"(Semantic `{src['semantic_score']:.2f}` | Keyword `{src['keyword_score']:.2f}`)"
                            )
                            st.code(src["snippet"], language="markdown")

                qid = msg.get("query_id")
                if qid:
                    fb_state = st.session_state.feedback_given.get(qid)
                    if fb_state:
                        st.caption(f"Feedback recorded: **{fb_state}**")
                    else:
                        c1, c2, _ = st.columns([1, 1, 6])
                        with c1:
                            if st.button("👍 Helpful", key=f"fb_up_{idx}_{qid}"):
                                ok_fb, _ = api_request(
                                    "POST",
                                    "/api/analytics/feedback",
                                    json_body={"query_id": qid, "rating": "helpful"},
                                )
                                if ok_fb:
                                    st.session_state.feedback_given[qid] = "helpful"
                                    st.rerun()
                        with c2:
                            if st.button("👎 Not Helpful", key=f"fb_dn_{idx}_{qid}"):
                                ok_fb, _ = api_request(
                                    "POST",
                                    "/api/analytics/feedback",
                                    json_body={"query_id": qid, "rating": "not_helpful"},
                                )
                                if ok_fb:
                                    st.session_state.feedback_given[qid] = "not_helpful"
                                    st.rerun()

    # Handle pending suggested question click or chat_input
    if st.session_state.pending_query:
        pending = st.session_state.pending_query
        st.session_state.pending_query = None
        submit_chat_query(pending)
        st.rerun()

    prompt = st.chat_input("Ask a Python or technical troubleshooting question...")
    if prompt:
        submit_chat_query(prompt)
        st.rerun()


def render_knowledge_base_page() -> None:
    st.markdown("### Knowledge Base Management")

    ok, kb = api_request("GET", "/api/documents")
    if not ok:
        st.error(kb)
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        f'<div class="ta-kpi"><div class="ta-kpi-label">Documents Indexed</div>'
        f'<div class="ta-kpi-val">{kb["total_documents"]}</div></div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        f'<div class="ta-kpi"><div class="ta-kpi-label">Total Text Chunks</div>'
        f'<div class="ta-kpi-val">{kb["total_chunks"]}</div></div>',
        unsafe_allow_html=True,
    )
    c3.markdown(
        f'<div class="ta-kpi"><div class="ta-kpi-label">Vector DB Status</div>'
        f'<div class="ta-kpi-val">{kb["vector_db_status"].upper()}</div></div>',
        unsafe_allow_html=True,
    )
    c4.markdown(
        f'<div class="ta-kpi"><div class="ta-kpi-label">Embedding Model</div>'
        f'<div class="ta-kpi-val" style="font-size:1.05rem;">{kb["embedding_model"]}</div></div>',
        unsafe_allow_html=True,
    )

    st.write("")
    up_col, sync_col = st.columns([3, 1])
    with up_col:
        uploaded_files = st.file_uploader(
            "Upload Technical Documents (PDF, TXT, Markdown, DOCX)",
            type=["pdf", "txt", "md", "markdown", "docx"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Ingest Uploaded Files", type="primary"):
            multipart = [
                ("files", (uf.name, uf.getvalue(), uf.type or "application/octet-stream"))
                for uf in uploaded_files
            ]
            with st.spinner("Parsing, chunking, embedding, and indexing..."):
                ok_up, res_list = api_request(
                    "POST", "/api/documents/upload", files=multipart, timeout=120.0
                )
            if ok_up:
                for item in res_list:
                    if item["status"] == "ingested":
                        st.success(item["message"])
                    elif item["status"] == "skipped_duplicate":
                        st.warning(item["message"])
                    else:
                        st.error(item["message"])
                st.rerun()
            else:
                st.error(res_list)

    with sync_col:
        st.write("")
        st.write("")
        if st.button("Reindex Local Docs", use_container_width=True):
            with st.spinner("Scanning data/documents..."):
                ok_re, res_re = api_request("POST", "/api/documents/reindex", timeout=120.0)
            if ok_re:
                ingested = sum(1 for r in res_re if r["status"] == "ingested")
                st.success(f"Reindex complete ({ingested} new document(s) added).")
                st.rerun()
            else:
                st.error(res_re)

    st.markdown("---")
    st.markdown("#### Indexed Documents")
    docs = kb.get("documents", [])
    if not docs:
        st.info("No documents indexed yet. Upload files above to populate the knowledge base.")
    else:
        for doc in docs:
            dcol1, dcol2, dcol3, dcol4 = st.columns([4, 1.5, 2.5, 1.2])
            dcol1.markdown(f"**`{doc['doc_name']}`** (`{doc['doc_id']}`)")
            dcol2.markdown(f"`{doc['file_type'].upper()}` · {doc['chunk_count']} chunks")
            dcol3.caption(doc.get("ingested_at", "")[:19].replace("T", " "))
            if dcol4.button("Delete", key=f"del_{doc['doc_id']}", use_container_width=True):
                ok_del, res_del = api_request(
                    "DELETE", f"/api/documents/{doc['doc_id']}"
                )
                if ok_del:
                    st.success(res_del["message"])
                    st.rerun()
                else:
                    st.error(res_del)

    st.markdown("---")
    st.markdown("#### Recent Ingestion Activity")
    ok_an, an_data = api_request("GET", "/api/analytics", params={"limit": 15})
    if ok_an and an_data.get("recent_ingestion_activity"):
        df_ing = pd.DataFrame(an_data["recent_ingestion_activity"])
        st.dataframe(df_ing, use_container_width=True, hide_index=True)
    else:
        st.caption("No ingestion activity recorded yet.")


def render_analytics_page() -> None:
    st.markdown("### Analytics, Observability & RAG Evaluation")

    ok, data = api_request("GET", "/api/analytics", params={"limit": 30})
    if not ok:
        st.error(data)
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Queries", data["total_queries"])
    c2.metric("Abstentions", data["abstained_queries"])
    c3.metric("Avg Latency (ms)", f"{data['avg_processing_time_ms']:.1f}")
    c4.metric("Cache Hit Rate", f"{data['cache_hit_rate'] * 100:.1f}%")
    c5.metric(
        "Feedback (👍 / 👎)",
        f"{data['helpful_count']} / {data['not_helpful_count']}",
    )

    st.write("")
    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("**Embedding Cache Stats**")
        st.json(data["embedding_cache_stats"])
    with cc2:
        st.markdown("**Retrieval Cache Stats**")
        st.json(data["retrieval_cache_stats"])

    st.markdown("---")
    st.markdown("#### Recent Query Observability Logs")
    if data["recent_queries"]:
        q_df = pd.DataFrame(data["recent_queries"])[
            [
                "timestamp",
                "query_preview",
                "llm_mode",
                "top_score",
                "abstained",
                "cache_hit",
                "retrieval_time_ms",
                "generation_time_ms",
                "processing_time_ms",
            ]
        ]
        st.dataframe(q_df, use_container_width=True, hide_index=True)
    else:
        st.info("Ask some questions in the Chat tab to populate telemetry.")

    st.markdown("---")
    st.markdown("#### Automated Evaluation Pipeline (`evaluation/test_queries.json`)")
    if st.button("Run Evaluation Suite", type="primary"):
        with st.spinner("Running retrieval & answer evaluation across test queries..."):
            ok_ev, ev_report = api_request("POST", "/api/evaluation/run", timeout=120.0)
        if ok_ev:
            st.session_state.last_eval_report = ev_report
        else:
            st.error(ev_report)

    report = st.session_state.last_eval_report
    if report:
        rm = report["retrieval_metrics"]
        am = report["answer_metrics"]
        ec1, ec2, ec3, ec4 = st.columns(4)
        ec1.metric(f"Precision@{report['k']}", f"{rm['precision_at_k']:.3f}")
        ec2.metric(f"Recall@{report['k']}", f"{rm['recall_at_k']:.3f}")
        ec3.metric("MRR", f"{rm['mrr']:.3f}")
        ec4.metric("Avg Retrieval Latency", f"{rm['avg_latency_ms']:.1f} ms")

        ac1, ac2, ac3, ac4 = st.columns(4)
        ac1.metric("Answer Relevance", f"{am['avg_answer_relevance']:.3f}")
        ac2.metric("Groundedness", f"{am['avg_groundedness']:.3f}")
        ac3.metric("Citation Coverage", f"{am['avg_citation_coverage']:.3f}")
        ac4.metric("Abstention Accuracy", f"{am['abstention_accuracy']:.3f}")

        st.dataframe(pd.DataFrame(report["details"]), use_container_width=True, hide_index=True)


def render_settings_page() -> None:
    st.markdown("### Pipeline & Model Settings")

    ok, cfg = api_request("GET", "/api/settings")
    if not ok:
        st.error(cfg)
        return

    with st.form("runtime_settings_form"):
        col1, col2 = st.columns(2)
        with col1:
            top_k = st.slider("Top-K Retrieved Chunks", 1, 15, int(cfg["top_k"]))
            threshold = st.slider(
                "Similarity / Relevance Threshold (Abstention Guard)",
                0.0,
                0.95,
                float(cfg["similarity_threshold"]),
                step=0.02,
            )
            alpha = st.slider(
                "Hybrid Search Alpha (1.0 = Dense Only, 0.0 = BM25 Only)",
                0.0,
                1.0,
                float(cfg["hybrid_search_alpha"]),
                step=0.05,
            )
        with col2:
            provider = st.selectbox(
                "LLM Provider",
                ["gemini", "fallback"],
                index=0 if cfg["llm_provider"] == "gemini" else 1,
            )
            temperature = st.slider(
                "LLM Temperature",
                0.0,
                1.0,
                float(cfg["llm_temperature"]),
                step=0.05,
            )
            enable_reranking = st.checkbox(
                "Enable Relevance Reranking & Deduplication",
                value=bool(cfg["enable_reranking"]),
            )
            enable_rewriting = st.checkbox(
                "Enable Query Rewriting",
                value=bool(cfg["enable_query_rewriting"]),
            )
            enable_cache = st.checkbox(
                "Enable Embedding & Retrieval Caching",
                value=bool(cfg["enable_cache"]),
            )

        submitted = st.form_submit_button("Save Settings", type="primary")
        if submitted:
            ok_up, updated = api_request(
                "PATCH",
                "/api/settings",
                json_body={
                    "top_k": top_k,
                    "similarity_threshold": threshold,
                    "hybrid_search_alpha": alpha,
                    "llm_provider": provider,
                    "llm_temperature": temperature,
                    "enable_reranking": enable_reranking,
                    "enable_query_rewriting": enable_rewriting,
                    "enable_cache": enable_cache,
                },
            )
            if ok_up:
                st.success("Runtime settings updated.")
                cfg = updated
            else:
                st.error(updated)

    st.markdown("---")
    st.markdown("#### Active Environment Status (Credentials Masked)")
    st.json(cfg)


def main() -> None:
    st.set_page_config(
        page_title="TechAssist AI · Technical Support RAG",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    inject_theme_css(st.session_state.dark_mode)

    health_ok, health_data = api_request("GET", "/health", timeout=5.0)
    render_sidebar(health_ok, health_data)

    page = st.session_state.nav_page
    if page == "Chat":
        render_chat_page()
    elif page == "Knowledge Base":
        render_knowledge_base_page()
    elif page == "Analytics":
        render_analytics_page()
    elif page == "Settings":
        render_settings_page()


if __name__ == "__main__":
    main()
