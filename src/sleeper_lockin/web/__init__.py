"""Modern FastAPI web backend for the Sleeper NBA Lock-In Pro dashboard."""

from sleeper_lockin.web.server import app, create_app

__all__ = ["app", "create_app"]
