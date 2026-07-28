import os
from pathlib import Path
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8001").rstrip("/")
API_KEY = os.getenv("API_KEY")

st.set_page_config(
    page_title="Enterprise Support Knowledge Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for state-of-the-art styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #2563eb, #7c3aed);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #64748b;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .stat-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .citation-card {
        background-color: #f1f5f9;
        border-left: 4px solid #3b82f6;
        padding: 0.75rem 1rem;
        border-radius: 4px;
        margin-bottom: 0.5rem;
    }
    .badge-similarity {
        background-color: #dbeafe;
        color: #1e40af;
        font-weight: 600;
        padding: 0.2rem 0.5rem;
        border-radius: 6px;
        font-size: 0.85rem;
    }
    .latency-badge {
        background-color: #f3e8ff;
        color: #6b21a8;
        font-weight: 600;
        padding: 0.25rem 0.6rem;
        border-radius: 6px;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    return headers


# Sidebar status
with st.sidebar:
    st.image("https://img.icons8.com/isometric-folders/100/brain.png", width=64)
    st.markdown("### Support RAG Assistant")
    st.caption("Powered by FastAPI & pgvector / SQLite")

    st.divider()

    st.markdown("#### System Health")
    try:
        health_resp = requests.get(f"{API_URL}/health", headers=api_headers(), timeout=5)
        if health_resp.ok:
            data = health_resp.json()
            st.success(f"Status: {data['status'].upper()}")
            st.info(f"Database: {data['database']}")
        else:
            st.error("API Degraded")
    except Exception as err:
        st.error(f"API Connection Error: {err}")

    st.divider()
    st.caption("Enterprise RAG System v1.0")


# Header section
st.markdown('<div class="main-header">Enterprise Support Knowledge Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Ask natural language support questions grounded exclusively in your indexed enterprise documentation.</div>',
    unsafe_allow_html=True,
)

tab_ask, tab_kb, tab_analytics = st.tabs(["💬 Ask Assistant", "📚 Knowledge Base", "📊 Analytics & Logs"])


# ----------------------------------------------------
# TAB 1: ASK ASSISTANT
# ----------------------------------------------------
with tab_ask:
    st.subheader("Ask a Support Question")
    question = st.text_area(
        "Enter your customer query:",
        placeholder="e.g. How do I reset my account password? Or What is the return policy?",
        height=100,
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        submit_btn = st.button("🔍 Get Answer", type="primary", use_container_width=True)

    if submit_btn and question:
        with st.spinner("Searching vector index and synthesizing grounded answer..."):
            try:
                response = requests.post(
                    f"{API_URL}/questions",
                    json={"question": question},
                    headers=api_headers(),
                    timeout=60,
                )
            except requests.RequestException as error:
                st.error(f"Failed to connect to API server: {error}")
                st.stop()

        if not response.ok:
            st.error(response.json().get("detail", "Question request failed."))
            st.stop()

        payload = response.json()

        st.markdown("---")
        res_col1, res_col2 = st.columns([3, 1])

        with res_col1:
            st.markdown("### Answer")
            st.markdown(f">{payload['answer']}")

        with res_col2:
            st.markdown(
                f'<span class="latency-badge">⏱️ Response Time: {payload["latency_ms"]} ms</span>',
                unsafe_allow_html=True,
            )

        st.markdown("### 📄 Citations & Sources")
        if payload["sources"]:
            for idx, source in enumerate(payload["sources"], start=1):
                page_str = source["page_number"] if source["page_number"] is not None else "N/A"
                sim_pct = round(source["similarity"] * 100, 1)
                st.markdown(
                    f"""
                    <div class="citation-card">
                        <strong>Source #{idx}:</strong> <code>{source['filename']}</code> (Page {page_str}) &nbsp;|&nbsp; 
                        <span class="badge-similarity">Relevance: {sim_pct}%</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.warning("No relevant knowledge base documents exceeded the similarity threshold.")


# ----------------------------------------------------
# TAB 2: KNOWLEDGE BASE MANAGEMENT
# ----------------------------------------------------
with tab_kb:
    st.subheader("Manage Documentation")

    upload_col, sample_col = st.columns([2, 1])

    with upload_col:
        st.markdown("#### Upload PDF Support Manual")
        uploaded_file = st.file_uploader("Select a single PDF file to index", type=["pdf"])

        if uploaded_file and st.button("📤 Upload to Knowledge Base", type="primary"):
            with st.spinner("Parsing text page by page, generating embeddings, and storing chunks..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/documents/upload",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                        headers=api_headers(),
                        timeout=120,
                    )

                    if resp.status_code == 201:
                        data = resp.json()
                        st.success(
                            f"Successfully ingested **{data['filename']}**! "
                            f"(Pages: {data['page_count']} | Chunks: {data['chunk_count']} | Status: {data['status'].upper()})"
                        )
                        st.rerun()
                    elif resp.status_code == 200:
                        data = resp.json()
                        st.info(
                            f"ℹ️ **Duplicate Document Detected**: `{data['filename']}` is already indexed in the Knowledge Base. "
                            f"(Document ID: `{data['document_id']}` | Pages: {data['page_count']} | Chunks: {data['chunk_count']})"
                        )
                    else:
                        try:
                            error_detail = resp.json().get("detail", "Failed to upload document.")
                        except Exception:
                            error_detail = resp.text or "Unexpected server error."
                        st.error(f"API Error ({resp.status_code}): {error_detail}")

                except requests.RequestException as error:
                    st.error(f"Connection Error: Could not reach the API server at `{API_URL}`. Details: {error}")

    with sample_col:
        st.markdown("#### Quick Seed Sample PDFs")
        st.caption("Seed pre-generated sample support FAQs into the knowledge base.")

        if st.button("⚡ Seed Sample Documents"):
            sample_dir = Path(__file__).resolve().parent.parent / "sample_documents"
            sample_files = list(sample_dir.glob("*.pdf"))

            if not sample_files:
                st.warning("No sample files found in sample_documents directory.")
            else:
                success_count = 0
                with st.spinner("Ingesting sample documents..."):
                    for sfile in sample_files:
                        with open(sfile, "rb") as f:
                            try:
                                resp = requests.post(
                                    f"{API_URL}/documents/upload",
                                    files={"file": (sfile.name, f.read(), "application/pdf")},
                                    headers=api_headers(),
                                    timeout=60,
                                )
                                if resp.ok:
                                    success_count += 1
                            except requests.RequestException:
                                pass

                st.success(f"Processed {success_count} sample document(s).")
                st.rerun()


    st.divider()
    st.markdown("#### Indexed Document Inventory")

    try:
        docs_resp = requests.get(f"{API_URL}/documents", headers=api_headers(), timeout=30)
        if docs_resp.ok:
            documents = docs_resp.json()
            if documents:
                for doc in documents:
                    doc_col1, doc_col2, doc_col3 = st.columns([3, 2, 1])
                    with doc_col1:
                        st.markdown(f"📄 **{doc['filename']}**")
                        st.caption(f"Pages: {doc.get('page_count', 1)} | Chunks: {doc.get('chunk_count', 0)}")

                    with doc_col2:
                        st.caption(f"Uploaded: {doc['uploaded_at'][:19].replace('T', ' ')}")
                    with doc_col3:
                        if st.button("🗑️ Delete", key=f"del_{doc['document_id']}"):
                            del_resp = requests.delete(
                                f"{API_URL}/documents/{doc['document_id']}",
                                headers=api_headers(),
                                timeout=30,
                            )
                            if del_resp.ok:
                                st.success("Document deleted.")
                                st.rerun()
                            else:
                                st.error("Failed to delete document.")
            else:
                st.info("No documents have been indexed yet. Upload a PDF or click 'Seed Sample Documents' above.")
        else:
            st.warning("Could not fetch document list from API.")
    except Exception as err:
        st.error(f"Error connecting to backend: {err}")


# ----------------------------------------------------
# TAB 3: ANALYTICS & QUERY LOGS
# ----------------------------------------------------
with tab_analytics:
    st.subheader("Query Audit Logs & Latency Analytics")

    try:
        logs_resp = requests.get(f"{API_URL}/logs?limit=50", headers=api_headers(), timeout=30)
        if logs_resp.ok:
            log_data = logs_resp.json()
            logs = log_data.get("logs", [])

            if logs:
                st.metric("Total Queries Logged", len(logs))

                for log in logs:
                    with st.expander(f"❓ Question: {log['question'][:80]}... ({log['latency_ms'] or 0} ms)"):
                        st.markdown(f"**Full Question:** {log['question']}")
                        st.markdown(f"**Answer:** {log['answer']}")
                        st.caption(f"Latency: {log['latency_ms']} ms | Timestamp: {log['created_at'][:19].replace('T', ' ')}")
                        if log.get("retrieved_chunk_ids"):
                            st.caption(f"Retrieved Chunks Count: {len(log['retrieved_chunk_ids'])}")
            else:
                st.info("No query logs recorded yet. Ask a question in the 'Ask Assistant' tab!")
        else:
            st.warning("Failed to retrieve query logs.")
    except Exception as err:
        st.error(f"Error fetching logs: {err}")
