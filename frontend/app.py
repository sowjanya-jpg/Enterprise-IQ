"""
EnterpriseIQ - Professional Streamlit UI
Phase 11 Frontend Implementation
"""

import streamlit as st
import httpx
import uuid
from datetime import datetime
from typing import Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BACKEND_URL = "http://localhost:8000"

# ---------------------------------------------------------------------------
# Page config — MUST be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EnterpriseIQ",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
/* ---- Global ---- */
html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', Arial, sans-serif;
}

/* ---- Header ---- */
.eiq-header {
    background: linear-gradient(135deg, #1a237e 0%, #0d47a1 100%);
    padding: 1.5rem 2rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    color: white;
}
.eiq-header h1 {
    margin: 0;
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.5px;
}
.eiq-header p {
    margin: 0.25rem 0 0;
    font-size: 0.95rem;
    opacity: 0.85;
}

/* ---- Sidebar brand ---- */
.sidebar-brand {
    text-align: center;
    padding: 1rem 0 1.5rem;
    border-bottom: 1px solid #e0e0e0;
    margin-bottom: 1rem;
}
.sidebar-brand .brand-emoji {
    font-size: 2.5rem;
    display: block;
}
.sidebar-brand .brand-name {
    font-size: 1.3rem;
    font-weight: 700;
    color: #1a237e;
}
.sidebar-brand .brand-sub {
    font-size: 0.75rem;
    color: #666;
}

/* ---- Status indicators ---- */
.status-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.4rem 0;
    font-size: 0.88rem;
}
.status-label { color: #444; flex: 1; }

/* ---- Doc card ---- */
.doc-card {
    background: #f8f9ff;
    border: 1px solid #c5cae9;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.6rem;
}
.doc-card .doc-name {
    font-weight: 600;
    color: #1a237e;
    font-size: 0.9rem;
    word-break: break-word;
}
.doc-card .doc-meta {
    color: #666;
    font-size: 0.78rem;
    margin-top: 0.2rem;
}

/* ---- Chat bubbles ---- */
.chat-container {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    padding: 1rem 0;
}
.bubble-row-user {
    display: flex;
    justify-content: flex-end;
}
.bubble-row-assistant {
    display: flex;
    justify-content: flex-start;
}
.bubble {
    max-width: 72%;
    padding: 0.85rem 1.1rem;
    border-radius: 16px;
    font-size: 0.93rem;
    line-height: 1.55;
    white-space: pre-wrap;
    word-wrap: break-word;
}
.bubble-user {
    background: #1565c0;
    color: white;
    border-bottom-right-radius: 4px;
}
.bubble-assistant {
    background: #f1f3f4;
    color: #212121;
    border-bottom-left-radius: 4px;
    border: 1px solid #e0e0e0;
}
.bubble-time {
    font-size: 0.72rem;
    color: #9e9e9e;
    margin-top: 0.2rem;
    text-align: right;
}
.bubble-time-left {
    text-align: left;
}

/* ---- Citation box ---- */
.citation-box {
    background: #e3f2fd;
    border-left: 3px solid #1565c0;
    border-radius: 0 6px 6px 0;
    padding: 0.6rem 0.9rem;
    margin: 0.3rem 0;
    font-size: 0.84rem;
}
.citation-box .cit-header {
    font-weight: 600;
    color: #0d47a1;
    margin-bottom: 0.2rem;
}
.citation-box .cit-snippet {
    color: #37474f;
    font-style: italic;
    white-space: pre-wrap;
}

/* ---- Empty state ---- */
.empty-state {
    text-align: center;
    padding: 4rem 2rem;
    color: #666;
}
.empty-state .empty-icon { font-size: 3.5rem; margin-bottom: 1rem; }
.empty-state h3 { color: #1a237e; margin-bottom: 0.5rem; }
.empty-state ol { text-align: left; display: inline-block; }

/* ---- Section headers ---- */
.section-header {
    font-size: 0.8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #546e7a;
    margin: 1rem 0 0.5rem;
    padding-bottom: 0.25rem;
    border-bottom: 1px solid #eceff1;
}

/* ---- Streamlit overrides ---- */
div[data-testid="stSidebar"] {
    background: #fafafa;
}
div[data-testid="stSidebarContent"] {
    padding-top: 0.5rem;
}
.stButton > button {
    border-radius: 8px;
    font-weight: 500;
}
div[data-testid="stChatMessageContent"] p { margin: 0; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def get_status_indicator(ready: bool) -> str:
    """Return colored circle emoji for status display."""
    return "🟢" if ready else "🔴"


def format_message_time(timestamp: str) -> str:
    """Convert ISO timestamp to human-friendly time string."""
    try:
        dt = datetime.fromisoformat(timestamp)
        now = datetime.now()
        if dt.date() == now.date():
            return dt.strftime("Today %H:%M")
        return dt.strftime("%b %d, %H:%M")
    except Exception:
        return timestamp


def format_citation(citation: dict) -> str:
    """Format a citation dict into a readable string."""
    filename = citation.get("filename", citation.get("source", "Unknown"))
    page = citation.get("page_number", citation.get("page", "?"))
    score = citation.get("score", citation.get("relevance_score", None))
    snippet = citation.get("text", citation.get("content", citation.get("snippet", "")))
    snippet = snippet.strip()
    if len(snippet) > 300:
        snippet = snippet[:300] + "…"
    parts = [f"📄 **{filename}**  —  Page {page}"]
    if score is not None:
        try:
            parts[0] += f"  (score: {float(score):.2f})"
        except (ValueError, TypeError):
            pass
    if snippet:
        parts.append(f'> "{snippet}"')
    return "\n".join(parts)


def call_api(method: str, endpoint: str, **kwargs) -> dict:
    """
    Central API caller with error handling.
    Returns dict with keys: 'ok' (bool), 'data' (dict|list), 'error' (str).
    """
    url = f"{BACKEND_URL}{endpoint}"
    # Use longer timeout for chat/upload (model loading + LLM generation on CPU)
    if "/chat" in endpoint or "/upload" in endpoint:
        timeout = httpx.Timeout(300.0, connect=10.0)
    else:
        timeout = httpx.Timeout(60.0, connect=10.0)
    try:
        with httpx.Client(timeout=timeout) as client:
            response = getattr(client, method.lower())(url, **kwargs)
        if response.status_code in (200, 201, 204):
            try:
                return {"ok": True, "data": response.json(), "error": None}
            except Exception:
                return {"ok": True, "data": {}, "error": None}
        else:
            try:
                detail = response.json().get("detail", response.text[:200])
            except Exception:
                detail = response.text[:200]
            return {"ok": False, "data": None, "error": f"HTTP {response.status_code}: {detail}"}
    except httpx.ConnectError:
        return {
            "ok": False,
            "data": None,
            "error": (
                "Cannot connect to EnterpriseIQ backend. "
                "Make sure the API server is running on http://localhost:8000."
            ),
        }
    except httpx.TimeoutException:
        return {"ok": False, "data": None, "error": "Request timed out. The backend may be busy."}
    except Exception as exc:
        return {"ok": False, "data": None, "error": f"Unexpected error: {exc}"}


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

def init_session_state():
    defaults = {
        "conversation_id": str(uuid.uuid4()),
        "messages": [],           # list of {"role", "content", "citations", "timestamp"}
        "selected_doc_ids": [],   # list of doc_id strings
        "documents": [],          # list of document dicts from backend
        "system_status": {},      # health data
        "status_loaded": False,
        "docs_loaded": False,
        "pending_delete_id": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# ---------------------------------------------------------------------------
# Data-fetch helpers
# ---------------------------------------------------------------------------

def fetch_status():
    result = call_api("get", "/api/health")
    if result["ok"]:
        st.session_state.system_status = result["data"]
    else:
        st.session_state.system_status = {"error": result["error"]}
    st.session_state.status_loaded = True


def fetch_documents():
    result = call_api("get", "/api/documents")
    if result["ok"]:
        data = result["data"]
        # accept both list and {"documents": [...]}
        if isinstance(data, list):
            st.session_state.documents = data
        elif isinstance(data, dict):
            st.session_state.documents = data.get("documents", [])
        else:
            st.session_state.documents = []
    else:
        st.session_state.documents = []
    st.session_state.docs_loaded = True


# Initial load
if not st.session_state.status_loaded:
    fetch_status()
if not st.session_state.docs_loaded:
    fetch_documents()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    # Brand
    st.markdown(
        """
        <div class="sidebar-brand">
            <span class="brand-emoji">🧠</span>
            <div class="brand-name">EnterpriseIQ</div>
            <div class="brand-sub">AI Document Intelligence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- System Status ----
    st.markdown('<div class="section-header">System Status</div>', unsafe_allow_html=True)

    status = st.session_state.system_status
    if "error" in status:
        st.error(f"⚠️ {status['error']}", icon=None)
    else:
        # Ollama / LLM
        llm_ready = status.get("ollama_ready", status.get("llm_ready", False))
        st.markdown(
            f'<div class="status-row">'
            f'{get_status_indicator(llm_ready)} <span class="status-label">Ollama LLM</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Embedding model
        embed_ready = status.get("embedding_ready", status.get("embeddings_ready", False))
        st.markdown(
            f'<div class="status-row">'
            f'{get_status_indicator(embed_ready)} <span class="status-label">Embedding Model</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Documents indexed
        doc_count = status.get("documents_indexed", status.get("document_count", len(st.session_state.documents)))
        docs_ready = doc_count > 0
        st.markdown(
            f'<div class="status-row">'
            f'{get_status_indicator(docs_ready)} <span class="status-label">Documents Indexed</span>'
            f'<strong style="color:#1a237e">{doc_count}</strong>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Vector store
        vs_ready = status.get("vector_store_ready", status.get("vector_store", False))
        if vs_ready is not None and vs_ready is not False:
            st.markdown(
                f'<div class="status-row">'
                f'{get_status_indicator(bool(vs_ready))} <span class="status-label">Vector Store</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

    if st.button("🔄 Refresh Status", use_container_width=True):
        fetch_status()
        st.rerun()

    st.divider()

    # ---- Document Management ----
    st.markdown('<div class="section-header">Document Management</div>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload PDF(s)",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Upload one or more PDF documents to index.",
    )

    if st.button("📤 Upload Documents", use_container_width=True, disabled=not uploaded_files):
        if uploaded_files:
            total = len(uploaded_files)
            success_count = 0
            with st.status(f"Indexing {total} document(s)…", expanded=True) as upload_status:
                progress = st.progress(0.0)
                for i, f in enumerate(uploaded_files, start=1):
                    size_mb = f.size / (1024 * 1024)
                    note = " (large file: this can take a few minutes)" if size_mb >= 10 else ""
                    st.write(f"⏳ {i}/{total} · **{f.name}** · {size_mb:.1f} MB{note}")
                    result = call_api(
                        "post",
                        "/api/upload",
                        files={"file": (f.name, f.getvalue(), "application/pdf")},
                    )
                    if result["ok"]:
                        success_count += 1
                        data = result.get("data") or {}
                        st.write(
                            f"✅ {f.name}: {data.get('page_count', '?')} pages, "
                            f"{data.get('chunk_count', '?')} chunks indexed"
                        )
                    else:
                        st.write(f"❌ {f.name}: {result['error']}")
                    progress.progress(i / total)
                failed = total - success_count
                upload_status.update(
                    label=f"Indexed {success_count}/{total} document(s)"
                    + (f" · {failed} failed" if failed else ""),
                    state="complete" if not failed else "error",
                    expanded=bool(failed),
                )
            # No st.rerun(): the document list below renders after this and
            # picks up the refreshed data, and the status panel stays visible.
            fetch_documents()
            fetch_status()

    if st.button("🔄 Refresh Documents", use_container_width=True):
        fetch_documents()
        st.rerun()

    # Document list
    docs = st.session_state.documents
    if docs:
        st.markdown(f"**{len(docs)} document(s) indexed:**")
        for doc in docs:
            doc_id = doc.get("id", doc.get("doc_id", ""))
            filename = doc.get("filename", doc.get("name", "Unknown"))
            pages = doc.get("page_count", doc.get("pages", "?"))
            chunks = doc.get("chunk_count", doc.get("chunks", "?"))
            uploaded_at = doc.get("upload_time", doc.get("uploaded_at", doc.get("created_at", "")))
            date_str = ""
            if uploaded_at:
                try:
                    dt = datetime.fromisoformat(uploaded_at)
                    date_str = dt.strftime("%b %d, %Y")
                except Exception:
                    date_str = uploaded_at[:10]

            # Build meta line
            meta_parts = []
            if pages != "?":
                meta_parts.append(f"Pages: {pages}")
            if chunks != "?":
                meta_parts.append(f"Chunks: {chunks}")
            if date_str:
                meta_parts.append(date_str)
            meta_line = " · ".join(meta_parts)

            st.markdown(
                f'<div class="doc-card">'
                f'<div class="doc-name">📄 {filename}</div>'
                f'<div class="doc-meta">{meta_line}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            col_del, _ = st.columns([1, 2])
            with col_del:
                btn_key = f"del_{doc_id}_{filename}"
                if st.button("🗑️ Delete", key=btn_key, use_container_width=True):
                    st.session_state.pending_delete_id = doc_id
                    st.rerun()

        # Confirm delete dialog
        if st.session_state.pending_delete_id:
            pending_id = st.session_state.pending_delete_id
            pending_doc = next(
                (d for d in docs if d.get("id", d.get("doc_id", "")) == pending_id), None
            )
            pending_name = pending_doc.get("filename", pending_id) if pending_doc else pending_id
            st.warning(f"⚠️ Delete **{pending_name}**? This cannot be undone.")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("✅ Confirm", key="confirm_delete", use_container_width=True):
                    with st.spinner("Deleting…"):
                        result = call_api("delete", f"/api/documents/{pending_id}")
                    if result["ok"]:
                        st.success("Document deleted.")
                        # Remove from selected if present
                        if pending_id in st.session_state.selected_doc_ids:
                            st.session_state.selected_doc_ids.remove(pending_id)
                    else:
                        st.error(f"Delete failed: {result['error']}")
                    st.session_state.pending_delete_id = None
                    fetch_documents()
                    fetch_status()
                    st.rerun()
            with c2:
                if st.button("❌ Cancel", key="cancel_delete", use_container_width=True):
                    st.session_state.pending_delete_id = None
                    st.rerun()
    else:
        st.caption("No documents indexed yet.")


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

# Header
st.markdown(
    """
    <div class="eiq-header">
        <h1>🧠 EnterpriseIQ</h1>
        <p>Intelligent Document Q&amp;A — Ask anything, get cited answers</p>
    </div>
    """,
    unsafe_allow_html=True,
)

docs = st.session_state.documents

# ---- Empty state ----
if not docs:
    st.markdown(
        """
        <div class="empty-state">
            <div class="empty-icon">📂</div>
            <h3>No documents indexed yet</h3>
            <p>Get started in three easy steps:</p>
            <ol>
                <li>Make sure the EnterpriseIQ backend is running on <code>localhost:8000</code></li>
                <li>Use the sidebar to upload one or more PDF documents</li>
                <li>Once indexed, start asking questions below</li>
            </ol>
            <p style="margin-top:1rem; color:#1565c0">
                💡 EnterpriseIQ uses RAG (Retrieval-Augmented Generation) to answer questions
                grounded in your documents, with source citations for every answer.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    # ---- Document filter ----
    doc_options = {
        d.get("filename", d.get("name", f"doc_{d.get('id', i)}")): d.get("id", d.get("doc_id", ""))
        for i, d in enumerate(docs)
    }

    selected_names = st.multiselect(
        "🗂️ Filter by document (leave empty to query all):",
        options=list(doc_options.keys()),
        default=[],
        placeholder="All documents",
    )
    st.session_state.selected_doc_ids = [doc_options[n] for n in selected_names]

    # ---- Answer mode ----
    mode_label = st.radio(
        "Mode",
        options=["💬 Ask", "⚖️ Compare documents"],
        horizontal=True,
        help=(
            "Compare mode pulls evidence from each selected document separately "
            "and returns a side-by-side comparison. It needs at least two "
            "documents (selected above, or all indexed documents if none are selected)."
        ),
    )
    st.session_state.chat_mode = "compare" if mode_label.startswith("⚖️") else "qa"

    st.divider()

    # ---- Conversation header ----
    col_title, col_clear = st.columns([5, 1])
    with col_title:
        st.markdown("### 💬 Conversation")
    with col_clear:
        if st.button("🗑️ Clear", use_container_width=True, help="Clear conversation history"):
            st.session_state.messages = []
            st.session_state.conversation_id = str(uuid.uuid4())
            st.rerun()

    # ---- Chat messages ----
    messages = st.session_state.messages

    chat_container = st.container()
    with chat_container:
        if not messages:
            st.markdown(
                '<p style="color:#9e9e9e; text-align:center; padding:2rem 0;">Ask a question below to get started.</p>',
                unsafe_allow_html=True,
            )
        else:
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                citations = msg.get("citations", [])
                timestamp = msg.get("timestamp", "")
                time_str = format_message_time(timestamp) if timestamp else ""

                if role == "user":
                    st.markdown(
                        f"""
                        <div class="bubble-row-user">
                            <div>
                                <div class="bubble bubble-user">{content}</div>
                                <div class="bubble-time">{time_str}</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="bubble-row-assistant">
                            <div>
                                <div class="bubble bubble-assistant">{content}</div>
                                <div class="bubble-time bubble-time-left">{time_str}</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    # Citations
                    if citations:
                        with st.expander(f"📚 Sources ({len(citations)} citation{'s' if len(citations) != 1 else ''})", expanded=False):
                            for i, cit in enumerate(citations, 1):
                                filename = cit.get("filename", cit.get("source", "Unknown"))
                                page = cit.get("page_number", cit.get("page", "?"))
                                score = cit.get("score", cit.get("relevance_score", None))
                                snippet = cit.get("text", cit.get("content", cit.get("snippet", "")))
                                snippet = snippet.strip()
                                if len(snippet) > 400:
                                    snippet = snippet[:400] + "…"

                                score_str = ""
                                if score is not None:
                                    try:
                                        score_str = f" &nbsp;·&nbsp; score: {float(score):.2f}"
                                    except (ValueError, TypeError):
                                        pass

                                snippet_html = f'<div class="cit-snippet">"{snippet}"</div>' if snippet else ""
                                st.markdown(
                                    f"""
                                    <div class="citation-box">
                                        <div class="cit-header">
                                            [{i}] 📄 {filename} &nbsp;·&nbsp; Page {page}{score_str}
                                        </div>
                                        {snippet_html}
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )

    st.divider()

    # ---- Input ----
    with st.form(key="chat_form", clear_on_submit=True):
        col_input, col_btn = st.columns([6, 1])
        with col_input:
            user_input = st.text_input(
                "Ask a question…",
                placeholder="e.g. What are the key findings of the report?",
                label_visibility="collapsed",
            )
        with col_btn:
            submitted = st.form_submit_button("Send ➤", use_container_width=True)

    if submitted and user_input.strip():
        question = user_input.strip()

        # Append user message
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
                "citations": [],
                "timestamp": datetime.now().isoformat(),
            }
        )

        # Call backend
        with st.spinner("🤔 Thinking…"):
            payload = {
                "question": question,
                "conversation_id": st.session_state.conversation_id,
                "mode": st.session_state.get("chat_mode", "qa"),
            }
            if st.session_state.selected_doc_ids:
                payload["doc_ids"] = st.session_state.selected_doc_ids

            result = call_api("post", "/api/chat", json=payload)

        if result["ok"]:
            data = result["data"]
            answer = data.get("answer", data.get("response", data.get("content", "No answer returned.")))
            citations = data.get("citations", data.get("sources", data.get("contexts", [])))
            # Update conversation_id if backend returns one
            if "conversation_id" in data:
                st.session_state.conversation_id = data["conversation_id"]

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "citations": citations,
                    "timestamp": datetime.now().isoformat(),
                }
            )
        else:
            error_msg = result["error"]
            # Friendly message for Ollama not running
            if "Cannot connect" in error_msg or "Connection" in error_msg.lower():
                friendly = (
                    "⚠️ **Backend not reachable.**\n\n"
                    "Please ensure the EnterpriseIQ API server is running:\n"
                    "```\npython -m uvicorn api.main:app --host 0.0.0.0 --port 8000\n```"
                )
            elif "ollama" in error_msg.lower():
                friendly = (
                    "⚠️ **Ollama is not running.**\n\n"
                    "Start Ollama and pull your model:\n"
                    "```\nollama serve\nollama pull llama3.2\n```"
                )
            else:
                friendly = f"⚠️ **Error:** {error_msg}"

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": friendly,
                    "citations": [],
                    "timestamp": datetime.now().isoformat(),
                }
            )

        st.rerun()
