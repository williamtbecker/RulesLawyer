"""
query.py — Weighted retrieval and answer generation

Weighting works on two levels:
  1. RETRIEVAL — More chunks are fetched from higher-priority (lower tier number) books
  2. PROMPTING  — The LLM is told the priority order and instructed to defer to higher
                  tier books when sources conflict

Priority config lives in source_priority.json — edit that to tune weights without
touching this code.

Usage:
    python query.py                         # Interactive mode
    python query.py -q "How does heat work" # Single question
    python query.py -q "..." --verbose      # Show retrieved chunks + tiers
"""

import argparse
import json
import textwrap
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path
from llm_client import get_llm_client

import os
from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))


# ── Configuration ─────────────────────────────────────────────────────────────

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

COLLECTION     = "battletech_rules"
EMBED_MODEL    = "all-MiniLM-L6-v2"
PRIORITY_FILE  = Path("./source_priority.json")

# Fallback chunk counts if source_priority.json is missing or incomplete
DEFAULT_RETRIEVAL = {
    "tier_1_chunks":    4,
    "tier_2_chunks":    2,
    "tier_3_chunks":    1,
    "tier_4_chunks":    1,
    "untiered_chunks":  2,
}

# ── Priority config loading ───────────────────────────────────────────────────

def load_priority_config() -> dict:
    """
    Load source_priority.json and build lookup structures.

    Returns a dict with:
      - by_filename: { "total_warfare.pdf": { tier, display_name, ... } }
      - by_tier:     { 1: ["total_warfare.pdf", ...], 2: [...], ... }
      - tier_names:  { 1: "Total Warfare, BattleMech Manual", ... }  (for prompt)
      - retrieval:   { "tier_1_chunks": 4, ... }
    """
    if not PRIORITY_FILE.exists():
        print(f"ℹ️  No {PRIORITY_FILE} found — all sources treated equally.")
        return {"by_filename": {}, "by_tier": {}, "tier_names": {}, "retrieval": DEFAULT_RETRIEVAL}

    with open(PRIORITY_FILE, "r") as f:
        raw = json.load(f)

    by_filename = {}
    by_tier     = {}

    for source in raw.get("sources", []):
        fn   = source["filename"]
        tier = source.get("tier", 99)
        by_filename[fn] = source
        by_tier.setdefault(tier, []).append(fn)

    # Build human-readable tier name strings for the system prompt
    tier_names = {}
    for tier, filenames in sorted(by_tier.items()):
        names = [by_filename[fn].get("display_name", fn) for fn in filenames]
        tier_names[tier] = ", ".join(names)

    retrieval = {**DEFAULT_RETRIEVAL, **raw.get("retrieval", {})}

    return {
        "by_filename": by_filename,
        "by_tier":     by_tier,
        "tier_names":  tier_names,
        "retrieval":   retrieval,
    }


def get_tier_for_chunk(chunk_meta: dict, priority: dict) -> int:
    """Return the tier number for a chunk based on its source filename."""
    filename = chunk_meta.get("filename", "")
    source   = priority["by_filename"].get(filename, {})
    return source.get("tier", 99)  # 99 = untiered / unknown

# ── System prompt builder ─────────────────────────────────────────────────────

def build_system_prompt(priority: dict) -> str:
    """
    Build the system prompt dynamically, embedding the source priority list
    so the LLM knows how to resolve conflicts between rulebooks.
    """
    # Build the tier list section only if we have priority data
    tier_section = ""
    if priority["tier_names"]:
        lines = ["SOURCE PRIORITY (highest to lowest authority):"]
        tier_labels = {1: "Primary", 2: "Standard", 3: "Supplemental", 4: "Low Priority"}
        for tier in sorted(priority["tier_names"].keys()):
            label = tier_labels.get(tier, f"Tier {tier}")
            lines.append(f"  Tier {tier} ({label}): {priority['tier_names'][tier]}")
        tier_section = "\n".join(lines)

    conflict_rule = (
        "5. CONFLICT RESOLUTION: If sources disagree on a rule, defer to the higher-tier "
        "source and explicitly note the discrepancy. Example: "
        "'Total Warfare (Tier 1) states X, while Alpha Strike (Tier 3) states Y — "
        "for standard play, follow Total Warfare.'"
    ) if tier_section else (
        "5. If sources disagree on a rule, note the discrepancy and cite both versions."
    )

    return f"""You are a precise and authoritative BattleTech rules assistant.
Your sole job is to answer questions about BattleTech tabletop game rules accurately.

You will be given CONTEXT PASSAGES extracted from official BattleTech rulebooks,
each tagged with its source book and page number. Then you will receive a QUESTION.

{tier_section}

Rules you must follow:
1. Answer ONLY using information present in the provided context passages.
2. If the answer is not in the context, say clearly: "I couldn't find that in the loaded rulebooks."
   Do NOT guess, infer, or use outside knowledge about BattleTech.
3. Always cite your sources at the end using this format:
      [Source: <Book Name>, p. <page number>]
   Include one citation per distinct source page you drew from.
4. When relevant, quote short specific passages (1–3 sentences max) directly from the context.
{conflict_rule}
6. Use plain, clear language. Preserve game terms exactly as written (e.g., "Target Number", "Piloting Skill Roll").
"""

# ── Weighted retrieval ────────────────────────────────────────────────────────

def retrieve_weighted(collection, question: str, priority: dict) -> list[dict]:
    """
    Perform tiered retrieval: query ChromaDB separately for each priority tier,
    fetching more chunks from higher-priority sources.

    Returns a deduplicated, tier-annotated list of chunk dicts.
    """
    retrieval_cfg = priority["retrieval"]
    by_tier       = priority["by_tier"]
    by_filename   = priority["by_filename"]

    # Map tier number → how many chunks to fetch
    tier_chunk_counts = {
        1:  retrieval_cfg.get("tier_1_chunks", 4),
        2:  retrieval_cfg.get("tier_2_chunks", 2),
        3:  retrieval_cfg.get("tier_3_chunks", 1),
        4:  retrieval_cfg.get("tier_4_chunks", 1),
        99: retrieval_cfg.get("untiered_chunks", 2),
    }

    seen_ids = set()
    all_chunks = []

    def run_query(n_results: int, where_filter: dict | None = None) -> list[dict]:
        """Helper: run a single ChromaDB query and normalize results."""
        kwargs = dict(
            query_texts=[question],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        if where_filter:
            kwargs["where"] = where_filter

        results = collection.query(**kwargs)
        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunk_id = f"{meta.get('filename','')}_p{meta.get('page','')}_c{meta.get('chunk_index','')}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                source_info = by_filename.get(meta.get("filename", ""), {})
                chunks.append({
                    "text":        doc,
                    "source_book": meta.get("source_book", source_info.get("display_name", "Unknown")),
                    "page":        meta.get("page", "?"),
                    "filename":    meta.get("filename", ""),
                    "similarity":  round(1 - dist, 3),
                    "tier":        source_info.get("tier", 99),
                })
        return chunks

    # ── Tiered queries ───────────────────────────────────────────────────────
    if by_tier:
        for tier, filenames in sorted(by_tier.items()):
            n = tier_chunk_counts.get(tier, 1)
            if n <= 0:
                continue

            # ChromaDB `where` filter: match any filename in this tier
            if len(filenames) == 1:
                where = {"filename": {"$eq": filenames[0]}}
            else:
                where = {"filename": {"$in": filenames}}

            # ChromaDB requires n_results <= number of items in collection;
            # catch the edge case where a book has very few chunks
            try:
                tier_chunks = run_query(n_results=n, where_filter=where)
                all_chunks.extend(tier_chunks)
            except Exception:
                # Fallback: just skip this tier's filtered query
                pass

        # Also grab untiered / unlisted sources
        untiered_n = retrieval_cfg.get("untiered_chunks", 2)
        listed_filenames = [fn for fns in by_tier.values() for fn in fns]
        if untiered_n > 0 and listed_filenames:
            try:
                where = {"filename": {"$nin": listed_filenames}}
                untiered = run_query(n_results=untiered_n, where_filter=where)
                all_chunks.extend(untiered)
            except Exception:
                pass

    # ── Fallback: unweighted query if no priority config or all queries failed ──
    if not all_chunks:
        total_n = sum(tier_chunk_counts.values())
        all_chunks = run_query(n_results=total_n)

    # Sort final list: tier first (ascending = higher priority first), then similarity
    all_chunks.sort(key=lambda c: (c["tier"], -c["similarity"]))
    return all_chunks


# ── Context block builder ─────────────────────────────────────────────────────

def build_context_block(chunks: list[dict], priority: dict) -> str:
    """Format retrieved chunks into a numbered context block for the LLM."""
    tier_labels = {1: "Primary", 2: "Standard", 3: "Supplemental", 4: "Low Priority"}
    lines = ["CONTEXT PASSAGES:", ""]

    for i, chunk in enumerate(chunks, 1):
        tier       = chunk.get("tier", 99)
        tier_label = tier_labels.get(tier, "Untiered")
        lines.append(
            f"[{i}] {chunk['source_book']}, Page {chunk['page']}  "
            f"| Tier {tier} ({tier_label})  | Relevance: {chunk['similarity']}"
        )
        lines.append("")
        lines.append(textwrap.indent(chunk["text"], "    "))
        lines.append("")

    return "\n".join(lines)


# ── Core pipeline ─────────────────────────────────────────────────────────────

def answer_question(collection, llm, question: str, priority: dict) -> dict:
    """
    Full RAG pipeline for a single question.
    Returns: { question, answer, chunks_used }
    """
    chunks        = retrieve_weighted(collection, question, priority)
    context_block = build_context_block(chunks, priority)
    system_prompt = build_system_prompt(priority)
    user_message  = f"{context_block}\n\nQUESTION: {question}"

    answer = llm.complete(system_prompt=system_prompt, user_message=user_message)

    return {
        "question":    question,
        "answer":      answer,
        "chunks_used": chunks,
    }


def display_result(result: dict, show_chunks: bool = False):
    """Pretty-print a result to the terminal."""
    tier_labels = {1: "★★★", 2: "★★ ", 3: "★  ", 4: "·  ", 99: "?  "}

    print("\n" + "═" * 70)
    print(f"❓ {result['question']}")
    print("─" * 70)
    print()
    for line in result["answer"].split("\n"):
        if line.strip():
            print(textwrap.fill(line, width=70, subsequent_indent="   "))
        else:
            print()

    if show_chunks:
        print("─" * 70)
        print("📄 Retrieved chunks (tier ★ = higher priority):")
        for i, c in enumerate(result["chunks_used"], 1):
            stars = tier_labels.get(c.get("tier", 99), "?")
            print(f"\n  [{i}] {stars} {c['source_book']}, p.{c['page']}  "
                  f"(similarity: {c['similarity']})")
            preview = c["text"][:180].replace("\n", " ")
            print(f"       \"{preview}...\"")

    print("═" * 70 + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def run_interactive(collection, llm, priority: dict):
    print("\n" + "═" * 70)
    print("  ⚙️  BattleTech Rules Assistant")
    if priority["tier_names"]:
        print(f"  Priority: {priority['tier_names'].get(1, 'none')} (Tier 1)")
    print("  Commands: 'verbose' to toggle source display | 'quit' to exit")
    print("═" * 70)

    show_chunks = False
    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGood hunting, Commander. o7")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Good hunting, Commander. o7")
            break
        if user_input.lower() == "verbose":
            show_chunks = not show_chunks
            print(f"  Source chunk display: {'ON' if show_chunks else 'OFF'}")
            continue

        print("\n⏳ Searching rulebooks...")
        try:
            result = answer_question(collection, llm, user_input, priority)
            display_result(result, show_chunks=show_chunks)
        except Exception as e:
            print(f"\n❌ Error: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", "-q", type=str, default=None)
    parser.add_argument("--verbose",  "-v", action="store_true")
    args = parser.parse_args()

    print("🗄️  Loading ChromaDB...")
    if not CHROMA_DIR.exists():
        raise FileNotFoundError("Run `python ingest.py` first.")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    collection = client.get_collection(name=COLLECTION, embedding_function=embed_fn)
    print(f"   {collection.count():,} chunks loaded.")

    priority = load_priority_config()
    llm      = get_llm_client()

    if args.question:
        result = answer_question(collection, llm, args.question, priority)
        display_result(result, show_chunks=args.verbose)
    else:
        run_interactive(collection, llm, priority)


if __name__ == "__main__":
    main()
