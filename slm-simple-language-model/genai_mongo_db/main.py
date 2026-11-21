from fastapi import FastAPI
import os
import uvicorn
from ollama_metrices import generate_response

app = FastAPI() #type:ignore

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="localhost://8081", port=port, log_level="info")

@app.get("/health")
def health_check():
    return {"message": "API is running"}

@app.get("/ask")
async def ask_question(prompt: str):
    response = await generate_response(prompt)
    return response