import chromadb

class VectorStore:
    
    
    # initialize the chromadb objects
    
    def __init__(self):
        
        self.client = chromadb.PersistentClient(
            path="./chroma_db"
        )
        
        self.collection = self.client.get_or_create_collection(
            name = "mini-gpt-collection"
        )
        
    def add_documents(self,documents):

        ids = []
        texts = []
        embeddings = []
        metadatas = []
        
        for index,doc in enumerate(documents):
            ids.append(f"chunk_{index}")
            texts.append(doc["text"])
            embeddings.append(doc["embedding"])
            metadatas.append({
                "source": doc["source"],
                "page": doc["page"]
            })
            
            
            self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
            )
        print(f"Stored {len(ids)} chunks in ChromaDB")
        
    def count(self):
        return self.collection.count()
    
    
    
if __name__ == "__main__":
    store = VectorStore()
    print("Total stored chunks:", store.count())


                