from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_FILE = PROJECT_ROOT / "DATA" / "train.jsonl"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

VOCAB_SIZE = 8000
MIN_FREQUENCY = 2
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[MASK]"]
