
import json
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

# 1. Folder paths
BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR.parent / "DATA" / "train.jsonl"

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Special tokens
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[MASK]"]

# 3. Read training stories
def read_stories():
    with open(TRAIN_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                story = record.get("text", "")

                if story.strip():
                    yield story

# 4. Create BPE tokenizer
tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))

tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
tokenizer.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=8000,
    min_frequency=2,
    special_tokens=SPECIAL_TOKENS,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
)

# 5. Train tokenizer
print("Training BPE tokenizer...")

tokenizer.train_from_iterator(read_stories(), trainer)

print("Tokenizer training completed!")
print("Vocabulary size:", tokenizer.get_vocab_size())

# 6. Save tokenizer
tokenizer.save(str(OUTPUT_DIR / "bpe_tokenizer.json"))

# 7. Save token-to-ID mapping
with open(OUTPUT_DIR / "vocabulary.json", "w", encoding="utf-8") as file:
    json.dump(
        tokenizer.get_vocab(),
        file,
        ensure_ascii=False,
        indent=2
    )

# 8. Test tokenization
sentence = "The student is learning artificial intelligence."

encoding = tokenizer.encode(sentence)

print("\nOriginal sentence:", sentence)
print("Tokens:", encoding.tokens)
print("Token IDs:", encoding.ids)
print("Number of tokens:", len(encoding.ids))
print("Decoded text:", tokenizer.decode(encoding.ids))

# 9. Verify saved files
print("\nSaved files:")

for file in OUTPUT_DIR.iterdir():
    print(file)

print("\nTokenization completed successfully!")
