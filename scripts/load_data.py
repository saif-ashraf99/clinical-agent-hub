"""Utility to ingest additional documents into the retrieval service.

This script demonstrates how to use the retrieval service’s `/index` API to
add new documents to the vector store.  It reads documents from a JSON file
(each item must have `title` and `text` fields) and sends them to the
retrieval service.  Run this script after the service is up.
"""

import argparse
import json
import httpx
from typing import List, Dict


def load_docs(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into retrieval service")
    parser.add_argument("json_path", help="Path to a JSON file containing a list of documents")
    parser.add_argument("--url", default="http://localhost:8001", help="Retrieval service base URL")
    args = parser.parse_args()
    docs = load_docs(args.json_path)
    payload = {
        "documents": [
            {"id": -1, "title": d.get("title", "doc"), "text": d.get("text", ""), "metadata": d.get("metadata", {})}
            for d in docs
        ]
    }
    with httpx.Client(timeout=30.0) as client:
        r = client.post(f"{args.url}/index", json=payload)
        r.raise_for_status()
        print(r.json())


if __name__ == "__main__":
    main()