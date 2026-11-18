# src/config.py
from pathlib import Path
import logging

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "literature.db"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
LOGS_DIR = DATA_DIR / "logs"
REPORTS_DIR = DATA_DIR / "reports"

ARXIV_API_URL = "https://export.arxiv.org/api/query"
DEFAULT_MODEL_NAME = "allenai/scibert_scivocab_uncased"
DEFAULT_CATEGORIES = ["cs.LG", "cs.CL", "cs.AI", "cs.CC", "math.OC"]
DEFAULT_DELAY_SECONDS = 3.0  # Respect arXiv API Terms of Use (1 req / 3s)
DEFAULT_RANDOM_SEED = 42


def ensure_directories() -> None:
    for directory in (DATA_DIR, EMBEDDINGS_DIR, LOGS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    ensure_directories()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(LOGS_DIR / "pipeline.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger