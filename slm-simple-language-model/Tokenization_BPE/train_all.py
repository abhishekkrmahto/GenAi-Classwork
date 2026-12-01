import argparse
import json
import sys
from pathlib import Path

# Make project-root modules importable when invoked as `python scripts/train_all.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.normalizers import BertNormalizer

from config import ARTIFACTS_DIR, DATA_FILE, VOCAB_SIZE, MIN_FREQUENCY, SPECIAL_TOKENS
from data_utils import read_stories


def export_hf_vocabulary(tokenizer: Tokenizer, output_path: Path, algorithm: str):
    """Export vocabulary ordered by token ID, with an explicit token/id mapping."""
    vocab = tokenizer.get_vocab()
    ordered = sorted(
        ({"token": token, "id": token_id} for token, token_id in vocab.items()),
        key=lambda item: item["id"],
    )
    payload = {
        "algorithm": algorithm,
        "vocab_size": len(ordered),
        "tokens": ordered,
        "token_to_id": {item["token"]: item["id"] for item in ordered},
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def train_bpe(data_path: Path, out_dir: Path, vocab_size: int, min_frequency: int):
    # Byte-level BPE, ByteLevel decoder, special tokens and initial alphabet.
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    tokenizer.train_from_iterator(read_stories(data_path), trainer=trainer)
    tokenizer.save(str(out_dir / "bpe_tokenizer.json"))

    export_hf_vocabulary(
        tokenizer,
        out_dir / "bpe_vocabulary.json",
        "BPE"
    )

    return tokenizer.get_vocab_size()


def train_wordpiece(data_path: Path, out_dir: Path, vocab_size: int, min_frequency: int):
    # WordPiece uses BERT-style basic pre-tokenization and ## continuation pieces.
    tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tokenizer.normalizer = BertNormalizer(lowercase=False, clean_text=True)
    tokenizer.pre_tokenizer = BertPreTokenizer()
    tokenizer.decoder = decoders.WordPiece(prefix="##")

    trainer = trainers.WordPieceTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        continuing_subword_prefix="##",
    )

    tokenizer.train_from_iterator(read_stories(data_path), trainer=trainer)
    tokenizer.save(str(out_dir / "wordpiece_tokenizer.json"))

    export_hf_vocabulary(
        tokenizer,
        out_dir / "wordpiece_vocabulary.json",
        "WordPiece"
    )

    return tokenizer.get_vocab_size()


def train_sentencepiece(data_path: Path, out_dir: Path, vocab_size: int, model_type: str):
    # SentencePiece trains directly from a text file.
    import sentencepiece as spm

    corpus_path = out_dir / "sentencepiece_corpus.txt"

    with corpus_path.open("w", encoding="utf-8") as output:
        for story in read_stories(data_path):
            output.write(story.replace("\n", " ") + "\n")

    prefix = out_dir / "sentencepiece"

    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(prefix),
        vocab_size=vocab_size,
        model_type=model_type,       # "bpe" or "unigram"
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="[PAD]",
        unk_piece="[UNK]",
        bos_piece="[BOS]",
        eos_piece="[EOS]",
        user_defined_symbols=["[MASK]"],
        hard_vocab_limit=False,
    )

    processor = spm.SentencePieceProcessor(
        model_file=str(prefix) + ".model"
    )

    pieces = []

    for token_id in range(processor.get_piece_size()):
        pieces.append({
            "token": processor.id_to_piece(token_id),
            "id": token_id,
            "score": processor.get_score(token_id),
            "type": (
                "UNKNOWN" if processor.is_unknown(token_id) else
                "CONTROL" if processor.is_control(token_id) else
                "NORMAL"
            ),
        })

    payload = {
        "algorithm": f"SentencePiece-{model_type}",
        "vocab_size": len(pieces),
        "tokens": pieces,
        "token_to_id": {p["token"]: p["id"] for p in pieces},
    }

    (out_dir / "sentencepiece_vocabulary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return processor.get_piece_size()


def main():
    parser = argparse.ArgumentParser(
        description="Train BPE, WordPiece and SentencePiece vocabularies."
    )

    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    parser.add_argument("--min-frequency", type=int, default=MIN_FREQUENCY)

    parser.add_argument(
        "--sentencepiece-model",
        choices=["bpe", "unigram"],
        default="bpe"
    )

    parser.add_argument(
        "--only",
        choices=["all", "bpe", "wordpiece", "sentencepiece"],
        default="all"
    )

    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    results = {}

    if args.only in ("all", "bpe"):
        results["bpe"] = train_bpe(
            args.data,
            args.output,
            args.vocab_size,
            args.min_frequency
        )

    if args.only in ("all", "wordpiece"):
        results["wordpiece"] = train_wordpiece(
            args.data,
            args.output,
            args.vocab_size,
            args.min_frequency
        )

    if args.only in ("all", "sentencepiece"):
        results["sentencepiece"] = train_sentencepiece(
            args.data,
            args.output,
            args.vocab_size,
            args.sentencepiece_model
        )

    (args.output / "training_summary.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(results, indent=2))
    print(f"Artifacts written to: {args.output.resolve()}")


if __name__ == "__main__":
    main()