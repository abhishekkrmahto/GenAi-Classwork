from sentence_transformers import SentenceTransformer

class EmbeddingEngine:
    
    # the object of class will be get intialized with model  = "paraphrase-multilingual-MiniLM-L12-v2" of SentenceTransformer
    
    def __init__(self):
        
        self.model = SentenceTransformer(
            "paraphrase-multilingual-MiniLM-L12-v2"
        )
    
    
    def generate_embedding(self,text):
        vector = self.model.encode(text)
        
        return vector.tolist()
    
    
    def generate_embeddings(self,texts):
        
        vectors = self.model.encode(texts)
        
        return vectors.tolist()
    


if __name__ == "__main__":
    
    engine = EmbeddingEngine()
    
    text = "EC2 Service of AWS provides Virtual Servers !!"
    
    embedding = engine.generate_embedding(text=text)
    
    print("DIMENTIONS = ",len(embedding))
    print("EMBEDDED DATA [first 10 values] = ",embedding[:10])
        
    