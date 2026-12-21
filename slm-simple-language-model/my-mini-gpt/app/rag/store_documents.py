from app.rag.embed_documents import embed_documents
from app.rag.vector_store import VectorStore

def store_pdf(file_path):
    
    print("Generating embedded documents")
    
    documents = embed_documents(file_path=file_path)
    
    print("Connecting to ChromaDB...")
    
    store = VectorStore()
    
    print("Saving Embedded Chunks in ChromaDB")
    
    store.add_documents(documents=documents)

    print("Total database records = ",store.count)
    


if __name__ == "__main__":
    
    file_path = "data/aws_notes.pdf"
    
    store_pdf(file_path=file_path) 
    