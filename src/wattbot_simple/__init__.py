from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
PAPERS_DIR = ROOT_DIR / "papers"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
