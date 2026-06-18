import streamlit as st
import pdfplumber
from streamlit import sidebar
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS


st.header("📚 Notebot: Ask Questions From Your Notes")
with sidebar:
    st.title("📝 My Notes")
    file = st.file_uploader("Upload your notes or textbook (PDF)", type="pdf")

if file is not None:
# Extract text using pdfplumber

    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

 # Clean the extracted text (remove TOC, page numbers, etc.)
    cleaned_lines = []
    for line in text.split("\n"):
        line = line.strip()
        if line and not line.lower().startswith("page") and "contents" not in line.lower() and "...." not in line:
            cleaned_lines.append(line)

    cleaned_text = "\n".join(cleaned_lines)

  # Chunk the cleaned text
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_text(cleaned_text)

    if not chunks:
      st.warning("⚠️ No usable text was extracted from the PDF. Please upload a readable, text-based PDF.")
      st.stop()

 # Create embeddings using HuggingFace
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
   # Create a FAISS vector store
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)

 # User Query Input
    user_query = st.text_input("🔍 Type your question:")

    if user_query:
        #  Perform semantic search
        similar_chunks = vector_store.similarity_search(user_query, k=2)

        # Display relevant results
        st.subheader("📄 Answer found in your notes:")
        for i, chunk in enumerate(similar_chunks):
            st.markdown(f"**🔹 Chunk {i + 1}:**")
            st.write(chunk.page_content)