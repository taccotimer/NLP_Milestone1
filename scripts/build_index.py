import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.retriever import build_index

if __name__ == "__main__":
    print(f"Indexed {build_index()} chunks")
