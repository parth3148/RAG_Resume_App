import os
import pickle
import shutil
import sys
from pathlib import Path
from typing import Optional, Tuple

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from rag_resume_app.ingestion.document_loader import DocumentLoader
from rag_resume_app.ingestion.text_splitter import TextSplitter
from rag_resume_app.ingestion.metadata import ResumeMetadataExtractor
from rag_resume_app.ingestion.link_downloader import (
    download_resumes_from_link,
    get_resumes_link,
)
from rag_resume_app.embeddings import EmbeddingService
from rag_resume_app.vectorstore import VectorStore

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_RESUME_DIRECTORY = os.path.join(PROJECT_ROOT, "rag_resume_app", "data", "resumes")
VECTOR_STORE_PATH = os.path.join(PROJECT_ROOT, "rag_resume_app", "data", "vector_store.pkl")
STATIC_RESUMES_DIR = os.path.join(PROJECT_ROOT, "static", "resumes")


def sync_to_static_resumes(source_dir: str | Path) -> None:
    """Ensure all resumes in source_dir and its subdirectories are copied to static/resumes for HTTP serving."""
    os.makedirs(STATIC_RESUMES_DIR, exist_ok=True)
    source_path = Path(source_dir)
    if not source_path.exists():
        return

    synced_count = 0
    for src_file in source_path.rglob("*"):
        if src_file.is_file() and src_file.suffix.lower() in {".pdf", ".docx", ".txt"}:
            dest_file = Path(STATIC_RESUMES_DIR) / src_file.name
            if not dest_file.exists() or dest_file.stat().st_mtime < src_file.stat().st_mtime:
                try:
                    shutil.copy2(src_file, dest_file)
                    synced_count += 1
                except Exception as e:
                    print(f"Warning: Could not sync '{src_file.name}' to static: {e}")

    if synced_count > 0:
        print(f"Synced {synced_count} resume file(s) to '{STATIC_RESUMES_DIR}'.")


def ingest_resumes(directory: str):
    """
    Ingests all resumes from a local directory (recursively scanning all subfolders).
    Extracts text, splits into chunks, extracts structured metadata, computes embeddings,
    and indexes documents into the VectorStore.
    """
    # If a URL was passed into ingest_resumes instead of a directory path, delegate to ingest_resumes_from_link
    if directory and (
        directory.startswith("http://")
        or directory.startswith("https://")
        or "drive.google.com" in directory
    ):
        return ingest_resumes_from_link(link=directory)

    print(f"Running the ingestion module for directory: {directory}...")
    loader = DocumentLoader(directory)
    resumes = loader.load_documents_with_text()

    if not resumes:
        print(f"Warning: No valid resume documents found in '{directory}'.")
        return VectorStore(), EmbeddingService()

    print(f"Loaded {len(resumes)} resume(s) across folders.")

    metadata_extractor = ResumeMetadataExtractor()
    text_splitter = TextSplitter()

    chunker = []
    document = []
    for resume in resumes:
        chunks = text_splitter.split_text(resume["text"])
        if chunks:
            chunker.append({"file_path": resume["file_path"], "chunks": chunks})

    for resume in chunker:
        metadata = metadata_extractor.extract(resume["chunks"], resume["file_path"])
        document.append({"page_content": resume["chunks"], "metadata": metadata, "embedding": None})

    print(f"Extracted metadata for {len(document)} document(s). Computing embeddings...")
    embedding_service = EmbeddingService()
    for doc in document:
        result = embedding_service.embed_document(doc)
        doc["embedding"] = [chunk["vector"] for chunk in result["chunks"]]
    print(f"Embedded {len(document)} document(s).")

    vector_store = VectorStore()
    vector_store.add_documents(document)
    print(f"Stored {len(vector_store.documents)} document(s) in the vector store.")

    for doc in document:
        meta = doc.get("metadata", {})
        print(
            f" - Document: {meta.get('name') or 'N/A'}, "
            f"Experience: {meta.get('experience')}, "
            f"File: {Path(meta.get('file_name', '')).name}, "
            f"Chunks: {len(doc.get('embedding', []))}"
        )

    # Sync files to static/resumes so Streamlit preview/download buttons work
    sync_to_static_resumes(directory)

    return vector_store, embedding_service


def ingest_resumes_from_link(
    link: Optional[str] = None,
    destination_dir: Optional[str | Path] = None,
    save_vector_store: bool = True,
) -> Tuple[VectorStore, EmbeddingService]:
    """
    Downloads resumes from a provided link (Google Drive folder, Drive file/zip, or direct URL)
    or from the RESUMES_LINK environment variable in .env, then ingests all resumes across all
    nested folders into the vector store.

    Parameters:
    ----------
    link : Optional[str]
        Link to Google Drive folder, file, or direct zip. If None, reads from .env.
    destination_dir : Optional[str | Path]
        Where to download the folders and resumes. Defaults to data/resumes/downloaded_resumes.
    save_vector_store : bool
        Whether to automatically save the vector store to VECTOR_STORE_PATH. Defaults to True.

    Returns:
    -------
    Tuple[VectorStore, EmbeddingService]
    """
    if not link:
        link = get_resumes_link()

    if not link:
        raise ValueError(
            "No resume link provided.\n"
            "Please configure `RESUMES_LINK=<your_link>` in your `.env` file, "
            "or pass the link parameter to `ingest_resumes_from_link(link)`."
        )

    print(f"Starting resume ingestion from link: {link}")
    downloaded_path = download_resumes_from_link(link=link, destination_dir=destination_dir)

    vector_store, embedding_service = ingest_resumes(downloaded_path)

    if save_vector_store:
        os.makedirs(os.path.dirname(VECTOR_STORE_PATH), exist_ok=True)
        with open(VECTOR_STORE_PATH, "wb") as f:
            pickle.dump(vector_store, f)
        print(f"Vector store successfully saved to: {VECTOR_STORE_PATH}")

    return vector_store, embedding_service


if __name__ == "__main__":
    link = get_resumes_link()
    if link:
        print(f"Found resume link in environment: {link}")
        vector_store, _ = ingest_resumes_from_link(link)
    else:
        print(f"No link found in .env. Checking default directory: {DEFAULT_RESUME_DIRECTORY}")
        vector_store, _ = ingest_resumes(DEFAULT_RESUME_DIRECTORY)
        with open(VECTOR_STORE_PATH, "wb") as f:
            pickle.dump(vector_store, f)
        print(f"Vector store saved to {VECTOR_STORE_PATH}")
