#!/usr/bin/env python3
"""
Rebuild the RAG index (Qdrant vectors + BM25 + knowledge graph) from every
*.pdf file next to the app, plus anything sitting in Supabase storage.

Usage:
  python scripts/rebuild_rag_index.py            # ingest new local PDFs only (default startup behavior)
  python scripts/rebuild_rag_index.py --force     # wipe and re-ingest everything from scratch
  python scripts/rebuild_rag_index.py --supabase  # also pull any PDFs sitting in Supabase storage

Use --force after changing chunking/embedding config (CHUNK_*, EMBEDDING_MODEL
in config.py) so the whole corpus gets re-chunked/re-embedded consistently.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Wipe existing chunks/vectors/graph and re-ingest everything")
    parser.add_argument("--supabase", action="store_true", help="Also ingest PDFs from Supabase storage bucket")
    args = parser.parse_args()

    # Import app lazily — this brings up the Flask app object and starts its
    # own background init threads (harmless for a one-off script; RAG state
    # lives on the module-level `rag` object we use below).
    import app as app_module
    rag = app_module.rag

    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if args.force:
        print("⚠️ --force: wiping existing chunks, vector store, and knowledge graph...")
        rag.chunks = []
        rag.chunks_by_id = {}
        rag.vector_store.clear()
        rag.knowledge_graph.nodes, rag.knowledge_graph.edges, rag.knowledge_graph.chunk_entities = {}, [], {}
        if os.path.exists(rag.metadata_path):
            os.remove(rag.metadata_path)
        rag.index_initialized = True  # skip load_or_create_index's file-load path, we just cleared it

    print(f"Ingesting local PDFs from {backend_dir} ...")
    print(rag.ingest_local_pdfs(backend_dir))

    if args.supabase:
        try:
            files = rag.supabase.storage.from_(rag.pdf_bucket).list()
            names = [f["name"] for f in (files or []) if f.get("name", "").lower().endswith(".pdf")]
            print(f"Found {len(names)} PDF(s) in Supabase bucket '{rag.pdf_bucket}'")
            for name in names:
                print(rag.download_and_process_pdf(name))
        except Exception as e:
            print(f"⚠️ Supabase ingestion skipped: {e}")

    print(f"\n📊 Done: {len(rag.chunks)} chunks, {rag.vector_store.count()} vectors in Qdrant, "
          f"{len(rag.knowledge_graph.nodes)} knowledge-graph entities.")


if __name__ == "__main__":
    main()
