from fastapi import FastAPI
import uvicorn
from generate import generate_content_stream_function, generate_text_function
from dotenv import load_dotenv
load_dotenv() 

# from generate import 


app = FastAPI()

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)


@app.get("/")
async def home():
    return "App is running"

@app.get("/generate-text")
async def generate_text(prompt: str):
    response = await generate_text_function(prompt) # type: ignore
    return response

@app.get("/generate-content-stream")
async def generate_content_stream(prompt: str, image_path: str = "images/monkey-thinking.png"):
    response = await generate_content_stream_function(prompt, image_path)

    result = ""

    async for chunk in response:
        result += chunk.text or ""

    return result