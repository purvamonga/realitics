"""python -m realitics.web [--port 8000]   (run from the repository root)"""
import argparse

import uvicorn

from .app import create_app

ap = argparse.ArgumentParser(prog="realitics.web")
ap.add_argument("--port", type=int, default=8000)
a = ap.parse_args()
uvicorn.run(create_app("."), host="127.0.0.1", port=a.port)
