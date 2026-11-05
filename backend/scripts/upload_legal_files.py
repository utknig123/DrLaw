#!/usr/bin/env python3
"""
Upload all legal PDF files from a local directory to Supabase Storage.

Usage:
  python scripts/upload_legal_files.py /path/to/legal/files
  python scripts/upload_legal_files.py  # uses LEGAL_FILES_DIR env or ./legal_files

Requires: SUPABASE_URL, SUPABASE_KEY in .env
"""
import os
import sys
import mimetypes
from pathlib import Path

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

from supabase import create_client

BUCKET = "legal_pdfs"
ALLOWED = {".pdf", ".txt", ".doc", ".docx"}


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("LEGAL_FILES_DIR", "legal_files")
    source_path = Path(source)

    if not source_path.exists():
        print(f"❌ Directory not found: {source_path}")
        print("   Create it and add PDF files, or pass path as argument.")
        sys.exit(1)

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_KEY")
    if not url or not key:
        print("❌ Set SUPABASE_URL and SUPABASE_KEY in .env")
        sys.exit(1)

    client = create_client(url, key)
    files = [f for f in source_path.rglob("*") if f.is_file() and f.suffix.lower() in ALLOWED]

    if not files:
        print(f"⚠️ No PDF/text files found in {source_path}")
        sys.exit(0)

    print(f"📁 Found {len(files)} files in {source_path}")
    uploaded, skipped, failed = 0, 0, 0

    for fp in files:
        remote_name = fp.name
        try:
            existing = client.storage.from_(BUCKET).list()
            names = {item["name"] for item in (existing or [])}
            if remote_name in names:
                print(f"⏭️  Skip (exists): {remote_name}")
                skipped += 1
                continue

            mime, _ = mimetypes.guess_type(str(fp))
            with open(fp, "rb") as f:
                data = f.read()
            client.storage.from_(BUCKET).upload(
                remote_name,
                data,
                {"content-type": mime or "application/pdf", "upsert": "true"},
            )
            print(f"✅ Uploaded: {remote_name} ({len(data) // 1024} KB)")
            uploaded += 1
        except Exception as e:
            print(f"❌ Failed {remote_name}: {e}")
            failed += 1

    print(f"\n📊 Done: {uploaded} uploaded, {skipped} skipped, {failed} failed")
    print("   Restart the app to rebuild the FAISS index with new documents.")


if __name__ == "__main__":
    main()
