"""
Flask entrypoint shim so `flask run` works from the repo root.

This exposes `app` by importing it from the real server module `api.api`.
That server defines all routes and configuration; this file is only here
to help Flask's auto-discovery find the application when you run:

    flask run

Alternatively, you can run explicitly:

    flask --app api.api:app run
"""

from api.api import app  # re-export for Flask CLI

__all__ = ["app"]

