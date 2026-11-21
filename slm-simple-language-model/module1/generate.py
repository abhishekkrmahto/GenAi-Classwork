from google import genai
import os
from PIL import Image  
from dotenv import load_dotenv

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


async def generate_text_function(prompt: str):
    load_dotenv()
    response = await client.aio.models.generate_content(
        model=os.getenv("GEMINI_MODEL"),  # type: ignore
        contents=prompt
    )
    return response.text  # type: ignore

async def generate_content_stream_function(
    prompt: str,
    image_path: str = "/images/monkey-thinking.png"
):
    image = Image.open(image_path)

    response = await client.aio.models.generate_content_stream(
        model=os.getenv("GEMINI_MODEL"),  # type: ignore
        contents=[prompt, image]
    )

    return response