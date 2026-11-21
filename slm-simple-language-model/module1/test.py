from google import genai
import os
from dotenv import load_dotenv
from PIL import Image # pillow package for image processing
load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

models = client.models.list()

# for model in models:
#     print(f"Model Name: {model.name} ") #type:ignore


# // ----------------- FOR TEXT GENERATION -----------------

# while True:
#     prompt = input("Enter your prompt: ")
#     response = client._models.generate_content(
#     model=os.getenv("GEMINI_MODEL"),  #type:ignore
#     contents=prompt
#     )
#     print(response.text)



# //------------------ FOR IMAGE GENERATION -----------------

image = Image.open("images/monkey-thinking.png") #type:ignore for image processing

while True:
    prompt = input("\nEnter your prompt: ")
    response = client._models.generate_content_stream(
    model=os.getenv("GEMINI_MODEL"),  #type:ignore
    contents=[prompt, image],
    )
    for chunk in response:
        if chunk.text:
            print(chunk.text, end="", flush=True)