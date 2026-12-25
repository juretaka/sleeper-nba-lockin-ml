"""Cloud Run entrypoint binding $PORT with vendored dependencies on sys.path."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for candidate in (ROOT / "vendor", ROOT / "src"):
    p = str(candidate)
    if candidate.exists() and p not in sys.path:
        sys.path.insert(0, p)


def main() -> None:
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    host = "0.0.0.0" if os.getenv("K_SERVICE") else "127.0.0.1"
    uvicorn.run("sleeper_lockin.web.server:app", host=host, port=port)


if __name__ == "__main__":
    main()
