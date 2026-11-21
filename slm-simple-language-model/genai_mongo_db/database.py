from pymongo import MongoClient #type:ignore
from dotenv import load_dotenv #type:ignore
from ollama import Client #type:ignore
import os
from datetime import datetime

load_dotenv()


def get_database():
    client = MongoClient(os.getenv("MONGO_URL", "mongodb://localhost:27017"))
    db = client[os.getenv("DATABASE_NAME", "genai_db")]
    print("Connected to MongoDB database:", db.name)
    return db

def connect_to_ollama():
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_client = Client(host=ollama_url)
    print("Connected to Ollama at:", ollama_url)
    return ollama_client


# MongoDB (local)
db = get_database()
collection = db["chats"]

# Ollama (local)
ollama = connect_to_ollama()


# testing db
user = {"name": "Abhisek", "insertion": datetime.now()}
test_collection = db["text"]

result = test_collection.insert_one(user)
now = datetime.now()
print("Inserted id:", result.inserted_id)
print("Insertion time:", now)

print(test_collection.find_one({"email": "abhishek.doe@example.com"}))