
import streamlit as st

from rag_pipeline import (
    extract_pdf_text,
    split_documents,
    create_vector_store,
    ask_question
)

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📚",
    layout="wide"
)

# -------------------------------
# CUSTOM CSS
# -------------------------------

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.title {
    font-size: 34px;
    font-weight: 700;
    color: #1e293b;
}

.subtitle {
    font-size: 16px;
    color: #64748b;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

.stButton button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# -------------------------------
# SESSION STATE
# -------------------------------

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0

if "document_names" not in st.session_state:
    st.session_state.document_names = []


# -------------------------------
# HEADER
# -------------------------------

st.markdown(
    '<div class="title">📚 AI Document Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload documents and interact with them '
    'using Retrieval-Augmented Generation (RAG).'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# -------------------------------
# SIDEBAR
# -------------------------------

with st.sidebar:

    st.header("📂 Document Upload")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "⚡ Process Documents",
        use_container_width=True
    )

    st.divider()

    st.subheader("⚙️ System Information")

    st.write("Embedding Model:")
    st.caption("all-MiniLM-L6-v2")

    st.write("Vector Database:")
    st.caption("FAISS")

    st.write("LLM:")
    st.caption("Groq - GPT-OSS 120B")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# -------------------------------
# DOCUMENT PROCESSING
# -------------------------------

if process_button:

    if not uploaded_files:

        st.warning("Please upload at least one PDF.")

    else:

        try:

            with st.spinner(
                "Extracting and processing documents..."
            ):

                documents = extract_pdf_text(
                    uploaded_files
                )

                chunks = split_documents(
                    documents
                )

                vector_store = create_vector_store(
                    chunks
                )

                st.session_state.vector_store = vector_store

                st.session_state.total_chunks = len(chunks)

                st.session_state.document_names = [
                    file.name for file in uploaded_files
                ]

                st.session_state.chat_history = []

            st.success(
                "Documents processed successfully!"
            )

        except Exception as e:

            st.error(f"Processing failed: {e}")


# -------------------------------
# DASHBOARD METRICS
# -------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Documents Uploaded",
        len(st.session_state.document_names)
    )

with col2:
    st.metric(
        "Total Text Chunks",
        st.session_state.total_chunks
    )

with col3:
    status = (
        "Ready"
        if st.session_state.vector_store
        else "Not Processed"
    )

    st.metric(
        "System Status",
        status
    )

st.divider()


# -------------------------------
# CHAT INTERFACE
# -------------------------------

st.subheader("💬 Ask Your Documents")

if st.session_state.vector_store is None:

    st.info(
        "Upload your PDF documents from the sidebar "
        "and click Process Documents to begin."
    )

else:

    st.success(
        "Your documents are ready. Ask any question!"
    )

    # Display chat history

    for chat in st.session_state.chat_history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):

            st.write(chat["answer"])

            with st.expander("📄 View Sources"):

                for source in chat["sources"]:

                    st.write(
                        f"**File:** {source['file']}"
                    )

                    st.write(
                        f"**Page:** {source['page']}"
                    )

                    st.caption(
                        source["content"][:500]
                    )

                    st.divider()

    # User question

    question = st.chat_input(
        "Ask something about your documents..."
    )

    if question:

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:

                    answer, sources = ask_question(
                        st.session_state.vector_store,
                        question
                    )

                    st.write(answer)

                    with st.expander("📄 View Sources"):

                        for source in sources:

                            st.write(
                                f"**File:** {source['file']}"
                            )

                            st.write(
                                f"**Page:** {source['page']}"
                            )

                            st.caption(
                                source["content"][:500]
                            )

                            st.divider()

                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer,
                        "sources": sources
                    })

                except Exception as e:

                    st.error(f"Error: {e}")
