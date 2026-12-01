import json
from pathlib import Path
from typing import Literal

import sentencepiece as spm
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

# Project root (assuming this file is inside scripts/)
ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

app = FastAPI(
    title="TinyStories Subword Tokenizer API",
    description="Compare BPE, WordPiece and SentencePiece tokenization and inspect learned vocabularies.",
    version="1.0.0",
)

# Load artifacts once when the API process starts.
hf_tokenizers = {}

for name in ("bpe", "wordpiece"):
    path = ARTIFACTS / f"{name}_tokenizer.json"
    if path.exists():
        hf_tokenizers[name] = Tokenizer.from_file(str(path))

sp_model_path = ARTIFACTS / "sentencepiece.model"
sentencepiece_processor = None

if sp_model_path.exists():
    sentencepiece_processor = spm.SentencePieceProcessor(
        model_file=str(sp_model_path)
    )


class TokenizeRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=20000)
    tokenizer: Literal["bpe", "wordpiece", "sentencepiece"] = "bpe"


class CompareRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=20000)


def encode_with(name: str, prompt: str):
    if name in hf_tokenizers:
        encoded = hf_tokenizers[name].encode(prompt)

        return {
            "tokenizer": name,
            "prompt": prompt,
            "tokens": encoded.tokens,
            "token_ids": encoded.ids,
            "token_count": len(encoded.ids),
            "decoded_text": hf_tokenizers[name].decode(encoded.ids),
        }

    if name == "sentencepiece" and sentencepiece_processor is not None:
        ids = sentencepiece_processor.encode(prompt, out_type=int)
        tokens = sentencepiece_processor.encode(prompt, out_type=str)

        return {
            "tokenizer": name,
            "prompt": prompt,
            "tokens": tokens,
            "token_ids": ids,
            "token_count": len(ids),
            "decoded_text": sentencepiece_processor.decode(ids),
        }

    raise HTTPException(
        status_code=503,
        detail=f"{name} tokenizer is not trained or its artifact is missing. "
               "Run `python scripts/train_all.py` first.",
    )


@app.get("/")
def root():
    return {
        "message": "TinyStories Tokenizer API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "loaded_tokenizers": sorted(
            list(hf_tokenizers.keys())
            + (["sentencepiece"] if sentencepiece_processor is not None else [])
        ),
    }


@app.post("/tokenize")
def tokenize(request: TokenizeRequest):
    return encode_with(request.tokenizer, request.prompt)


@app.post("/compare")
def compare(request: CompareRequest):
    return {
        "prompt": request.prompt,
        "results": {
            name: encode_with(name, request.prompt)
            for name in ("bpe", "wordpiece", "sentencepiece")
        },
    }


@app.get("/vocabulary/{algorithm}")
def get_vocabulary(
    algorithm: Literal["bpe", "wordpiece", "sentencepiece"],
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
):
    path = ARTIFACTS / f"{algorithm}_vocabulary.json"

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No vocabulary file found for {algorithm}.",
        )

    payload = json.loads(path.read_text(encoding="utf-8"))
    tokens = payload["tokens"]

    return {
        "algorithm": payload["algorithm"],
        "vocab_size": payload["vocab_size"],
        "offset": offset,
        "limit": limit,
        "tokens": tokens[offset:offset + limit],
    }


@app.get("/vocabulary/{algorithm}/search")
def search_vocabulary(
    algorithm: Literal["bpe", "wordpiece", "sentencepiece"],
    q: str = Query(..., min_length=1),
    limit: int = Query(50, ge=1, le=500),
):
    path = ARTIFACTS / f"{algorithm}_vocabulary.json"

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No vocabulary file found for {algorithm}.",
        )

    payload = json.loads(path.read_text(encoding="utf-8"))

    matches = [
        item
        for item in payload["tokens"]
        if q.casefold() in item["token"].casefold()
    ]

    return {
        "algorithm": payload["algorithm"],
        "query": q,
        "matches": matches[:limit],
        "match_count": len(matches),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="localhost", port=8000, log_level="info")