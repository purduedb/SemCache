import json
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import httpx

from eval.config import API_BASE

START_TIMEOUT_S = 300
CATALOG_TABLES = ["concepts", "judgments", "executions", "evolutions", "pending"]


def server_ok(url: str = API_BASE) -> bool:
    try:
        return httpx.get(f"{url}/", timeout=3.0).status_code == 200
    except httpx.HTTPError:
        return False


def require_server() -> None:
    if not server_ok():
        sys.exit(
            f"ERROR: SemCache server not reachable at {API_BASE}\n"
            "Start it with:  uv run --env-file .env uvicorn semcache.app:app"
        )


def reset(client: httpx.Client) -> None:
    client.post(f"{API_BASE}/eval/reset", timeout=60.0).raise_for_status()


def save_catalog(client: httpx.Client, out_dir: Path) -> dict:
    snapshot = {}
    for name in CATALOG_TABLES:
        params = {"top_values": 20} if name == "concepts" else {"limit": 100_000}
        resp = client.get(f"{API_BASE}/stateful/{name}", params=params, timeout=60.0)
        resp.raise_for_status()
        snapshot[name] = resp.json()
    (out_dir / "catalog.json").write_text(json.dumps(snapshot, indent=1, default=str))
    return client.get(f"{API_BASE}/stateful/stats", timeout=10.0).json()


@contextmanager
def server(port: int, env: dict[str, str], log_path: Path) -> Iterator[str]:
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            sys.exit(f"ERROR: port {port} is in use; stop that server or pick another --port")
    url = f"http://127.0.0.1:{port}"
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "semcache.app:app", "--port", str(port), "--log-level", "warning"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + START_TIMEOUT_S
            while not server_ok(url):
                if proc.poll() is not None:
                    sys.exit(f"ERROR: server exited with code {proc.returncode}, see {log_path}")
                if time.monotonic() > deadline:
                    sys.exit(f"ERROR: server not up after {START_TIMEOUT_S}s, see {log_path}")
                time.sleep(1.0)
            yield url
        finally:
            proc.terminate()
            proc.wait(timeout=30)
