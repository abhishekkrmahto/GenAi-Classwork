from fastapi import FastAPI
from pydantic import BaseModel, Field
# from TOKENIZATION.TSET import OUTPUT_DIR
from TSET import OUTPUT_DIR
from tokenizers import Tokenizer #type:ignore

app = FastAPI()

# Load once at startup. Swap in your own tokenizer.

api_tokenizer = Tokenizer.from_file(str(OUTPUT_DIR / "bpe_tokenizer.json"))
# or: api_tokenizer = Tokenizer.from_file("tokenizer.json")


class TokenizeRequest(BaseModel):
    text: str = Field(min_length=1)


@app.get("/")
async def root():
    return {"message": "Hello, World!"}


@app.post("/tokenize")
def tokenize_text(request: TokenizeRequest):
    encoding = api_tokenizer.encode(request.text)
    return {
        "text": request.text,
        "tokens": encoding.tokens,
        "token_ids": encoding.ids,
        "token_count": len(encoding.ids),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="localhost", port=8000, log_level="info")