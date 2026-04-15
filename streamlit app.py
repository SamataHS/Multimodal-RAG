import streamlit as st
import tempfile
import pdfplumber
import os
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

# Set your GROQ API Key from environment variable
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY environment variable is not set. Please set it before running the app.")

# Initialize global variable for vector database
vectordb = None

# Function to process the PDF, generate embeddings, and set up the vector database
def process_pdf(file_obj, pdf_name):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_pdf:
            temp_pdf.write(file_obj.read())
            temp_pdf.flush()

            # Use pdfplumber to extract text from PDF
            st.info(f"Extracting text from {pdf_name}...")
            documents = []
            with pdfplumber.open(temp_pdf.name) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    text = page.extract_text()
                    if text:
                        documents.append(Document(page_content=text, metadata={"source": f"{pdf_name} - page {page_num}"}))

            if not documents:
                st.error(f"No documents loaded from {pdf_name}.")
                return []

            st.info(f"Splitting text into chunks...")
            # Smaller chunks to better capture all content from all PDFs
            text_splitter = CharacterTextSplitter(chunk_size=150, chunk_overlap=15)
            texts = text_splitter.split_documents(documents)

            if not texts:
                st.error(f"No text chunks were generated from {pdf_name}.")
                return []

            return texts

    except Exception as e:
        st.error(f"Error processing {pdf_name}: {e}")
        return []

# Main Streamlit app
def main():
    global vectordb
    st.title("PDF Processing and Querying with LLM")

    # Initialize session state
    if "processed_pdfs" not in st.session_state:
        st.session_state.processed_pdfs = set()
    if "all_documents" not in st.session_state:
        st.session_state.all_documents = []

    uploaded_files = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)

    if uploaded_files:
        # Process new files only
        new_files = [f for f in uploaded_files if f.name not in st.session_state.processed_pdfs]

        if new_files:
            st.info(f"Processing {len(new_files)} new file(s)...")

            all_texts = []
            for uploaded_file in new_files:
                texts = process_pdf(uploaded_file, uploaded_file.name)
                st.write(f"📄 {uploaded_file.name}: {len(texts)} chunks extracted")
                all_texts.extend(texts)
                st.session_state.processed_pdfs.add(uploaded_file.name)

            if all_texts:
                st.session_state.all_documents.extend(all_texts)
                st.success(f"✅ Processed {len(new_files)} PDF(s)! Total files: {len(st.session_state.processed_pdfs)}")

        # Always recreate vector database if we have documents (to include all PDFs)
        if st.session_state.all_documents:
            st.write(f"📊 Total documents in session: {len(st.session_state.all_documents)}")
            st.info("Generating embeddings (this may take a minute)...")
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )
            st.info("Creating unified vector database for all PDFs...")
            vectordb = Chroma.from_documents(st.session_state.all_documents, embeddings)
            st.success(f"✅ Vector database ready! Searching across {len(st.session_state.processed_pdfs)} PDF(s) with {len(st.session_state.all_documents)} total documents")

        # Display processed PDFs
        if st.session_state.processed_pdfs:
            with st.expander(f"📄 Processed PDFs ({len(st.session_state.processed_pdfs)})"):
                for pdf_name in sorted(st.session_state.processed_pdfs):
                    st.write(f"✓ {pdf_name}")

    user_query = st.text_input("Ask a question about the PDF(s):")

    if st.button("Submit Query"):
        if not vectordb:
            st.error("Please upload and process a PDF before querying.")
        elif not user_query:
            st.error("Please enter a query.")
        else:
            try:
                retriever = vectordb.as_retriever(search_kwargs={"k": 5})

                # Pass the GROQ API key directly when creating the ChatGroq instance
                llm = ChatGroq(model='llama-3.3-70b-versatile', temperature=0, groq_api_key=GROQ_API_KEY)

                # Retrieve relevant documents
                docs = retriever.invoke(user_query)

                # Format context from retrieved documents
                context = "\n\n".join([doc.page_content for doc in docs]) if docs else "No relevant information found."

                # Create prompt
                prompt_text = f"""You are a helpful assistant. Answer the following question based on the provided context.

Context:
{context}

Question: {user_query}

Answer:"""

                # Get answer from LLM
                response = llm.invoke(prompt_text)
                answer = response.content if hasattr(response, 'content') else str(response)

                st.write("### Result:")
                st.write(answer)

                if docs:
                    st.write("### Source Documents:")
                    # Show unique sources
                    sources = list(dict.fromkeys([doc.metadata.get('source', 'Unknown Source') for doc in docs]))
                    for i, source in enumerate(sources, 1):
                        st.write(f"{i}. {source}")
                else:
                    st.warning("No source documents found.")

            except Exception as e:
                st.error(f"Error during query: {e}")

if __name__ == "__main__":
    main()
