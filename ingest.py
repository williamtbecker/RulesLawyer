"""
ingest.py — Parse BattleTech PDFs into chunks and store in ChromaDB

Run this once (or again whenever you add new rulebooks):
    python ingest.py

Filtering is controlled by book_config.json — edit that file to:
  - Skip page ranges (front matter, fiction sections, appendices)
  - Drop chunks containing specific strings (inline flavor text headers)
  - Set minimum rules-signal density required to keep a chunk

Flow:
  1. Find all PDFs in ./data/
  2. Per-book config loaded from book_config.json
  3. Extract text page by page, skipping configured ranges
  4. Chunk text with overlap
  5. Filter chunks by content rules
  6. Embed and upsert into ChromaDB
"""

import re
import json
import fitz  # PyMuPDF
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

COLLECTION  = "battletech_rules"
CONFIG_FILE = Path("./book_config.json")

CHUNK_SIZE    = 400
CHUNK_OVERLAP = 80

EMBED_MODEL = "all-MiniLM-L6-v2"

# ── Rules-signal vocabulary ───────────────────────────────────────────────────
# Chunks that contain NONE of these words are likely pure flavor/fiction text.
# This is the "smell test" — real rules pages almost always mention at least
# one of these terms. Tune this list based on what slips through.

RULES_SIGNAL_WORDS = [
    # Core mechanics
    "roll", "dice", "modifier", "penalty", "bonus", "target number",
    "to-hit", "attack", "damage", "armor", "structure", "heat",
    # Unit terms
    "mech", "battlemech", "vehicle", "unit", "hex", "movement",
    "jump", "walk", "run", "pilot", "crew",
    # Rules grammar
    "must", "may not", "cannot", "if the", "when a", "per hex",
    "add", "subtract", "apply", "result", "table", "see p.",
    # BattleTech-specific
    "bv", "battle value", "tonnage", "critical", "cluster",
    "initiative", "phase", "round", "turn",
]

# A chunk must contain at least this many signal words to be kept.
# Set to 0 to disable this filter entirely.
MIN_SIGNAL_WORDS = 2

# ── Load book config ──────────────────────────────────────────────────────────

def load_book_config() -> dict:
    if not CONFIG_FILE.exists():
        print(f"ℹ️  No {CONFIG_FILE} found — using defaults (no filtering).")
        return {}
    with open(CONFIG_FILE, "r") as f:
        return json.load(f)


def get_config_for_book(book_config: dict, filename: str) -> dict:
    """Return the config for a specific PDF, falling back to defaults."""
    defaults = book_config.get("_defaults", {})
    book     = book_config.get(filename, {})
    return {
        "skip_page_ranges": book.get("skip_page_ranges",
                            defaults.get("skip_page_ranges", [])),
        "skip_if_contains": book.get("skip_if_contains",
                            defaults.get("skip_if_contains", [])),
        # Authority weighting — stored in chunk metadata, used at query time
        "weight":           book.get("weight",
                            defaults.get("weight", 0.75)),
        "tier_label":       book.get("tier_label",
                            defaults.get("tier_label", "Rulebook")),
    }


def build_skip_set(skip_page_ranges: list) -> set:
    """
    Convert [[start, end], ...] range list into a flat set of page numbers.
    Pages are 1-indexed to match PDF page numbers humans use.
    """
    skip = set()
    for entry in skip_page_ranges:
        if isinstance(entry, list) and len(entry) == 2:
            start, end = entry
            skip.update(range(start, end + 1))
        elif isinstance(entry, int):
            skip.add(entry)
    return skip

# ── Text helpers ──────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks

# ── Filtering ─────────────────────────────────────────────────────────────────

def chunk_contains_skip_string(chunk: str, skip_strings: list[str]) -> bool:
    """Return True if the chunk contains any of the skip trigger strings."""
    lower = chunk.lower()
    return any(s.lower() in lower for s in skip_strings)


def chunk_has_rules_signal(chunk: str, min_signals: int = MIN_SIGNAL_WORDS) -> bool:
    """
    Return True if the chunk contains at least min_signals rules-vocabulary words.
    This catches fiction/flavor text that doesn't hit specific skip strings.
    Set min_signals=0 to disable.
    """
    if min_signals == 0:
        return True
    lower = chunk.lower()
    count = sum(1 for word in RULES_SIGNAL_WORDS if word in lower)
    return count >= min_signals


def should_keep_chunk(chunk: str, skip_strings: list[str]) -> tuple[bool, str]:
    """
    Run all filters. Returns (keep: bool, reason: str).
    reason is only populated when the chunk is rejected, for logging.
    """
    if chunk_contains_skip_string(chunk, skip_strings):
        preview = chunk[:80].replace('\n', ' ')
        return False, f"skip_string match: \"{preview}...\""

    if not chunk_has_rules_signal(chunk):
        preview = chunk[:80].replace('\n', ' ')
        return False, f"no rules signal words: \"{preview}...\""

    return True, ""

# ── Main ingestion ────────────────────────────────────────────────────────────

def ingest_pdf(pdf_path: Path, collection, book_name: str, book_cfg: dict):
    print(f"\n📖 Processing: {book_name} ({pdf_path.name})")

    skip_pages    = build_skip_set(book_cfg["skip_page_ranges"])
    skip_strings  = book_cfg["skip_if_contains"]

    if skip_pages:
        print(f"   ⏭️  Skipping {len(skip_pages)} pages based on config")
    if skip_strings:
        print(f"   🚫 Skipping chunks containing: {skip_strings}")

    doc = fitz.open(str(pdf_path))
    total_pages   = len(doc)

    all_chunks    = []
    all_ids       = []
    all_metadatas = []
    skipped_pages    = 0
    skipped_chunks   = 0
    kept_chunks      = 0

    for page_num in range(total_pages):
        page_1indexed = page_num + 1

        # ── Page-level skip ──────────────────────────────────────────────────
        if page_1indexed in skip_pages:
            skipped_pages += 1
            continue

        page     = doc[page_num]
        raw_text = page.get_text("text")
        cleaned  = clean_text(raw_text)

        if len(cleaned) < 50:
            continue  # Near-empty page (art, chapter divider)

        chunks = chunk_text(cleaned, CHUNK_SIZE, CHUNK_OVERLAP)

        for chunk_idx, chunk in enumerate(chunks):
            keep, reason = should_keep_chunk(chunk, skip_strings)

            if not keep:
                skipped_chunks += 1
                continue

            chunk_id = f"{pdf_path.stem}_p{page_1indexed}_c{chunk_idx}"
            all_chunks.append(chunk)
            all_ids.append(chunk_id)
            all_metadatas.append({
                "source_book": book_name,
                "filename":    pdf_path.name,
                "page":        page_1indexed,
                "chunk_index": chunk_idx,
            })
            kept_chunks += 1

    doc.close()

    if not all_chunks:
        print(f"  ⚠️  No usable chunks after filtering. Check your book_config.json page ranges.")
        return

    # Upsert in batches
    batch_size = 100
    for i in range(0, len(all_chunks), batch_size):
        batch_end = i + batch_size
        collection.upsert(
            documents=all_chunks[i:batch_end],
            ids=all_ids[i:batch_end],
            metadatas=all_metadatas[i:batch_end],
        )

    print(f"  ✅ {kept_chunks} chunks kept | "
          f"{skipped_pages} pages skipped | "
          f"{skipped_chunks} chunks filtered out")


def extract_book_name(pdf_path: Path) -> str:
    stem = pdf_path.stem.replace("_", " ").replace("-", " ")
    return stem.title()


def main():
    if not DATA_DIR.exists():
        DATA_DIR.mkdir()
        print(f"📁 Created {DATA_DIR}/ — place your rulebook PDFs there, then re-run.")
        return

    pdf_files = list(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"⚠️  No PDFs found in {DATA_DIR}/")
        return

    book_config = load_book_config()

    print(f"🗄️  Connecting to ChromaDB at {CHROMA_DIR}/")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    collection = client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"}
    )

    print(f"\n📚 Found {len(pdf_files)} PDF(s) to ingest:")
    for f in pdf_files:
        print(f"   • {f.name}")

    for pdf_path in pdf_files:
        book_name = extract_book_name(pdf_path)
        book_cfg  = get_config_for_book(book_config, pdf_path.name)
        ingest_pdf(pdf_path, collection, book_name, book_cfg)

    total = collection.count()
    print(f"\n🎉 Ingestion complete — {total:,} total chunks in ChromaDB.")
    print(f"   Tip: Re-run ingest.py any time you update book_config.json.\n")


if __name__ == "__main__":
    main()
