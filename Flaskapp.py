from flask import Flask, request, jsonify, render_template
import os
import tempfile
import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

app = Flask(__name__)

# Set your GROQ API Key from environment variable
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY environment variable is not set. Please set it before running the app.")
vectordb = None  # Global variable for vector database


# Function to process the PDF, generate embeddings, and setup vector database
def process_pdf(file_obj):
    try:
        # Save the uploaded PDF file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_pdf:
            temp_pdf.write(file_obj.read())
            temp_pdf.flush()

            # Use pdfplumber to extract text from PDF
            with pdfplumber.open(temp_pdf.name) as pdf:
                documents = []
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        documents.append(Document(page_content=text, metadata={"source": f"page_{page.page_number}"}))

            if not documents:
                return "No text could be extracted from the PDF.", None

            # Split the text into chunks
            text_splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=50)
            texts = text_splitter.split_documents(documents)

            if not texts:
                return "No text chunks were generated.", None

            # Generate embeddings using HuggingFace
            embeddings = HuggingFaceEmbeddings()

            # Initialize the Chroma vector database
            global vectordb
            vectordb = Chroma.from_documents(texts, embeddings, persist_directory=".")

            if not vectordb:
                return "Failed to initialize Chroma vector database.", None

            return "PDF processed successfully!", vectordb

    except Exception as e:
        return str(e), None


@app.route('/')
def index():
    return render_template('index.html')


# Route for uploading the PDF via a form
@app.route('/upload', methods=['POST'])
def upload_pdf():
    file = request.files.get('file')

    if not file or file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Process the uploaded PDF
    message, db = process_pdf(file)

    if db is None:
        return jsonify({'error': message}), 400

    return jsonify({'message': message}), 200


# Route for handling user queries after the PDF is processed
@app.route('/query', methods=['POST'])
def query_pdf():
    global vectordb

    if not vectordb:
        return jsonify({'error': 'No PDF processed or vector database not initialized'}), 400

    user_query = request.json.get('query')

    if not user_query:
        return jsonify({'error': 'No query provided'}), 400

    try:
        # Setup retriever
        retriever = vectordb.as_retriever()

        # Initialize the ChatGroq model with the GROQ API key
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

        return jsonify({
            'result': answer,
            'source': docs[0].metadata.get('source', 'Unknown Source') if docs else 'Unknown Source'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)