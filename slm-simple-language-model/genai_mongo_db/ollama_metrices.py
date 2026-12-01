from dotenv import load_dotenv
import ollama
import os
import pymongo
import datetime
import asyncio

load_dotenv()

MODEL_NAME = "llama3.2:3b"


def configure_database():
    mongo_url = os.getenv("MONGO_URL", "mongodb://localhost:27017")
    database_name = os.getenv("DATABASE_NAME", "genai_db")
    client = pymongo.MongoClient(mongo_url)
    return client[database_name]


def configure_ollama():
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    return ollama.AsyncClient(host=ollama_url)


db = configure_database()
llm = configure_ollama()
conversation_collection = db["conversations"]


async def generate_response(prompt: str):
    prompt = "your are a dsa instructor you only answer questions related to DSA else say i can't help you with this problem ask me question related to DSA: this is the question:-" + prompt.strip()
    start_time = datetime.datetime.now()
    response = await llm.generate(model=MODEL_NAME, prompt=prompt)
    end_time = datetime.datetime.now()

    input_tokens = response.prompt_eval_count or 0
    output_tokens = response.eval_count or 0
    elapsed = (end_time - start_time).total_seconds()

    result = {
        "provider": "Ollama",
        "model": MODEL_NAME,
        "prompt": prompt,
        "response": response.response,
        "tokens": input_tokens + output_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "timestamp": start_time,
        "generated_at": end_time,
        "response_time": elapsed,
        "total_duration_ms": (response.total_duration or 0) / 1e6,
    }

    # pymongo is blocking, so run the insert in a worker thread
    await asyncio.to_thread(conversation_collection.insert_one, result)

    return result["response"]