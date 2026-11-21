from certifi import contents
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from google import genai
import os
from dotenv import load_dotenv
from PIL import Image
from motor.motor_asyncio import AsyncIOMotorClient # type:ignore

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL")
mongo_url = os.getenv("MONGO_URL")
db_client  = AsyncIOMotorClient(mongo_url)
db = db_client["genai_db"]
user_db = db["users"]

client = genai.Client(api_key=api_key)

app = FastAPI()

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000, log_level="info")

@app.get("/")
def read_root():
    return {"Hello": "World"}

class User(BaseModel):
    username: str
    password: str


@app.post("/register")
async def register_user(user: User):
    existing_user = await user_db.find_one({"username": user.username})
    if existing_user:
        return {"message": "Username already exists."}

    await user_db.insert_one(user.model_dump())
    return {"message": "User registered successfully."}


@app.get("/generate/text")
async def generate_text(prompt: str):
    response = await client.aio.models.generate_content(
        model=model_name,  # type: ignore
        contents=prompt
    )
    return {"response": response.text}


@app.get("/ask/image")
async def ask_image(prompt:str):
    image = Image.open("images/monkey-thinking.png")
    response = await client.aio.models.generate_content_stream(
        model = model_name, #type:ignore
        contents = [prompt,image]
    )
    
    result = ""
    async for chunk in response:
        result+=chunk.text or ""
    
    return result

@app.get("/ask/audio")
async def ask_audio(prompt:str):
    audio_path = "audio/my-audio.mp3"
    audio_file = open(audio_path, "rb")