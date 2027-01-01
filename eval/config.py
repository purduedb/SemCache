import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

RESULTS_DIR: Path = PROJECT_ROOT / "results"

API_BASE: str = os.environ.get("SEMCACHE_URL", "http://127.0.0.1:8000")

MOVIE_DIR: Path = Path(os.environ.get("SEMBENCH_DIR", PROJECT_ROOT / "data" / "sembench_movies"))

SEMVIEWS_DIR: Path = Path(os.environ.get("SEMVIEWS_DIR", PROJECT_ROOT / "data" / "semviews"))

MODEL: dict = {
    "base_url": os.environ["LLM_BASE_URL"],
    "model": os.environ["LLM_MODEL"],
    "secret": os.environ["LLM_API_KEY"],
}
