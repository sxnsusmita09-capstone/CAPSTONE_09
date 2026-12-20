"""Build and verify the Part D retrieval index."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from support_retrieval import SupportRetriever


def main():
    retriever = SupportRetriever()

    count = retriever.collection.count()
    expected = len(retriever.ids)

    assert count == expected
    assert count > 0

    print("--- INDEX VERIFICATION ---")
    print("Collection:", retriever.collection.name)
    print("Indexed documents:", count)
    print("Embedding shape:", retriever.embeddings.shape)
    print("Collection metadata:", retriever.collection.metadata)
    print("INDEX BUILD AND VERIFICATION PASSED")


if __name__ == "__main__":
    main()
