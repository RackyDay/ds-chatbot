from pathlib import Path
import re
import unicodedata

RAW_DIR = Path("data/gutenberg")
CLEAN_DIR = Path("data/cleaned")
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE)
END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE)

METADATA_PREFIXES = (
    "Title:",
    "Author:",
    "Release date:",
    "Language:",
    "Credits:",
    "Produced by:",
    "Posting date:",
    "Updated:",
)


def strip_gutenberg_boilerplate(text: str) -> str:
    start = START_RE.search(text)
    if start:
        text = text[start.end():]

    end = END_RE.search(text)
    if end:
        text = text[:end.start()]

    return text


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufeff", "")
    text = text.replace("\xa0", " ")

    # Remove trailing spaces on each line
    text = "\n".join(line.rstrip() for line in text.splitlines())

    # Remove common metadata lines
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if any(stripped.startswith(prefix) for prefix in METADATA_PREFIXES):
            continue
        lines.append(line)

    text = "\n".join(lines)

    # Collapse excessive blank lines
    text = re.sub(r"\n{4,}", "\n\n\n", text)

    # Collapse excessive spaces but preserve newlines
    text = re.sub(r"[ \t]{2,}", " ", text)

    return text.strip()


def clean_book(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="ignore")
    text = strip_gutenberg_boilerplate(text)
    text = normalize_text(text)
    return text

def gutenberg_id(path):
    match = re.search(r"\d+", path.stem)
    return match.group() if match else path.stem

def version_score(path):
    stem = path.stem

    if stem.endswith("-0"):
        return 3      # newest UTF-8 version
    elif stem.endswith("-8"):
        return 2
    elif stem.endswith("-h"):
        return 1      # HTML/text variant
    else:
        return 0      # old/plain version

latest_by_id = {}

for path in RAW_DIR.glob("*.txt"):
    book_id = gutenberg_id(path)

    if (
        book_id not in latest_by_id
        or version_score(path) > version_score(latest_by_id[book_id])
    ):
        latest_by_id[book_id] = path

files_to_clean = list(latest_by_id.values())

for path in files_to_clean:
    cleaned = clean_book(path)

    # Skip very small files
    if len(cleaned) < 2_000:
        print(f"Skipping short file: {path.name}")
        continue

    out_path = CLEAN_DIR / path.name
    out_path.write_text(cleaned, encoding="utf-8")

    print(f"Cleaned {path.name} -> {out_path}")