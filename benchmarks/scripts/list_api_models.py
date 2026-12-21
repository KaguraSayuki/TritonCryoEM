"""List available model IDs from an OpenAI-compatible endpoint (reads API key from stdin)."""

from __future__ import annotations

import json
import sys
import urllib.request


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python list_api_models.py <base_url>")
    base_url = sys.argv[1].rstrip("/")
    api_key = sys.stdin.readline().strip()
    if not api_key:
        raise SystemExit("Missing API key on stdin")
    req = urllib.request.Request(
        f"{base_url}/models",
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "TritonCryoEM-Eval/0.2.3",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ids = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
    print(json.dumps({"count": len(ids), "models": ids[:80]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
