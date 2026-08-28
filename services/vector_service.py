import os
import chromadb
from chromadb.utils import embedding_functions
from langchain.text_splitter import RecursiveCharacterTextSplitter

class VectorService:
    def __init__(self):
        self.persist_directory = os.path.join(os.getcwd(), 'chroma_db')
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name="quiz_documents",
            embedding_function=self.embedding_fn
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )

    def process_and_store(self, text, document_id):
        """Split text into chunks and store them in ChromaDB using fast local ONNX embeddings."""
        if not text.strip():
            raise ValueError("Document is empty.")
            
        chunks = self.text_splitter.split_text(text)
        ids = [f"{document_id}_{i}" for i in range(len(chunks))]
        metadatas = [{"document_id": document_id, "chunk_index": i} for i in range(len(chunks))]
        
        self.collection.upsert(
            documents=chunks,
            ids=ids,
            metadatas=metadatas
        )
        return True

    def get_relevant_content(self, document_id, k=10):
        """Retrieve the relevant chunks for a given document."""
        results = self.collection.get(where={"document_id": document_id})
        
        if not results or not results['documents']:
            return ""
            
        documents = results['documents']
        return "\n\n".join(documents[:k])
