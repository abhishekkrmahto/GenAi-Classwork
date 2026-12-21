from app.rag.ingest import ingest_pdf
from app.rag.embeddings import EmbeddingEngine

def embed_documents(file_path):
    
    chunks = ingest_pdf(file_path=file_path)
    
    engine = EmbeddingEngine()
    
    texts = [
        chunk["text"] for chunk in chunks
    ]
    
    
    vectors = engine.generate_embeddings(texts=texts)
    
    embedded_documents = []
    
    for chunk,vector in zip(chunks,vectors):
        
        embedded_documents.append({
            "text": chunk["text"],
            "page": chunk["page"],
            "source": chunk["source"],
            "embedding": vector
        })
        
    return embedded_documents


if __name__ == "__main__":

    documents = embed_documents("data/aws_notes.pdf")

    print("Total embedded chunks:", len(documents))

    print(
        "Vector dimensions:",
        len(documents[0]["embedding"])
    )