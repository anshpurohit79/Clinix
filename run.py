"""Cross-platform uvicorn launcher ensuring SelectorEventLoop on Windows."""

import asyncio
import sys

import uvicorn


def main() -> None:
    """Start the Clinix FastAPI server on 127.0.0.1:8000."""
    if sys.platform == "win32":
        config = uvicorn.Config("src.api.main:app", host="127.0.0.1", port=8000)
        server = uvicorn.Server(config)
        asyncio.run(server.serve(), loop_factory=asyncio.SelectorEventLoop)
    else:
        uvicorn.run("src.api.main:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
