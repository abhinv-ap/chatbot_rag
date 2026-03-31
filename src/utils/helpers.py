import hashlib
from pathlib import Path
from typing import Optional


def hash_file(file_path: str | Path) -> str:
    """Return an MD5 hash of a file — used to detect duplicate uploads."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def sanitise_collection_name(name: str) -> str:
    """
    ChromaDB collection names must be 3-63 chars, alphanumeric + hyphens,
    start/end with alphanumeric. This turns any string into a valid name.
    """
    import re
    clean = re.sub(r"[^a-zA-Z0-9-]", "-", name)
    clean = re.sub(r"-+", "-", clean).strip("-")
    clean = clean[:63]
    if len(clean) < 3:
        clean = clean + "doc"
    return clean.lower()


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it doesn't exist and return its Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def format_sources(source_docs: list) -> list[dict]:
    """
    Convert LangChain Document objects to plain dicts
    for display in the UI.
    """
    sources = []
    for doc in source_docs:
        sources.append({
            "page": doc.metadata.get("page", "?") + 1,
            "source": Path(doc.metadata.get("source", "unknown")).name,
            "snippet": doc.page_content[:300].strip(),
        })
    return sources
