from pathlib import Path
import random

CLEAN_DIR = Path("data/cleaned")
OUT_FILE = Path("data/tokenizer_corpus.txt")

NUM_BOOKS = 100

files = list(CLEAN_DIR.glob("*.txt"))

selected = random.sample(files, min(NUM_BOOKS, len(files)))

with OUT_FILE.open("w", encoding="utf-8") as out:
    for path in sorted(selected):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue

        out.write(text)
        out.write("\n\n<|endoftext|>\n\n")

print(f"Wrote corpus to {OUT_FILE}")