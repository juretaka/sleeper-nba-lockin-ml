"""Cloud Run entrypoint binding $PORT with vendored dependencies on sys.path."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
for candidate in (ROOT / "vendor", ROOT / "src"):
    p = str(candidate)
    if candidate.exists() and p not in sys.path:
        sys.path.insert(0, p)


def main() -> None:
    try:
        import pyarrow as pa

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
    except Exception:
        pass

    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    host = "0.0.0.0" if os.getenv("K_SERVICE") else "127.0.0.1"
    uvicorn.run("sleeper_lockin.web.server:app", host=host, port=port)


if __name__ == "__main__":
    main()
