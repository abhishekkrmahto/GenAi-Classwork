from app.rag.embeddings import EmbeddingEngine
from app.rag.vector_store import VectorStore

class Retriever:
    
    def __init__(self):
        
        self.embedding_engine = EmbeddingEngine()
        
        self.vector_store = VectorStore()
        
    
    
    def retrieve(self, query, top_k=3, max_distance=1.0):

        total_documents = self.vector_store.count()

        if total_documents == 0:
            return []

        query_embedding = self.embedding_engine.generate_embedding(query)

        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total_documents)
        )

        retrieved_chunks = []

        documents = results["documents"][0] #type:ignore
        metadatas = results["metadatas"][0] #type:ignore
        distances = results["distances"][0] #type:ignore

        for text, metadata, distance in zip(
            documents, metadatas, distances
        ):

            # Filter irrelevant chunks
            if distance > max_distance:
                continue

            retrieved_chunks.append({
                "text": text,
                "source": metadata["source"],
                "page": metadata["page"],
                "distance": distance
            })

        return retrieved_chunks



if __name__ == "__main__":

    retriever = Retriever()

    query = input("Ask MiniGPT: ")

    results = retriever.retrieve(query)

    for i, result in enumerate(results):

        print(f"\n--- Result {i + 1} ---")

        print("Source:", result["source"])

        print("Page:", result["page"])

        print("Distance:", result["distance"])

        print("Text:", result["text"])
