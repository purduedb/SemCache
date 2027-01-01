import sys

import httpx

from eval.config import API_BASE, MODEL
from eval.server import require_server


def main() -> None:
    require_server()
    table = {"attributes": ["text"], "ids": ["preflight"], "data": [["I loved this movie."]]}
    resp = httpx.post(
        f"{API_BASE}/filter",
        json={"model": MODEL, "inst": "The text is positive.", "forced": True, "rows": table},
        timeout=180.0,
    )
    if resp.status_code != 200 or not resp.json()["usage"]["total_tokens"]:
        sys.exit(f"ERROR: {MODEL['model']} at {MODEL['base_url']} gave no answer through the server; check .env")
    print(f"OK: {MODEL['model']} answered through the server at {API_BASE}")


if __name__ == "__main__":
    main()
