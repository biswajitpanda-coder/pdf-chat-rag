import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

st.set_page_config(page_title="Chat with PDF", layout="wide")

st.title("📄 Chat with PDF (RAG App)")
st.write("Ask questions from your PDF using AI-powered retrieval.")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file is not None:
    # Save PDF
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF uploaded successfully!")

    # Load PDF
    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # Split text
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    # Embeddings (FREE)
    embeddings = HuggingFaceEmbeddings()
    db = FAISS.from_documents(chunks, embeddings)

    # Question input
    question = st.text_input("Ask a question from the PDF")

    if question:
        docs = db.similarity_search(question)

        # Combine retrieved text
        context = " ".join([doc.page_content for doc in docs])

        st.subheader("📌 Answer:")
        st.write(context[:1000])

        # Optional: show sources
        with st.expander("🔍 See retrieved content"):
            for i, doc in enumerate(docs):
                st.write(f"**Chunk {i+1}:**")
                st.write(doc.page_content)
                st.write("---")