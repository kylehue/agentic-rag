"""Development server: `python -m run`. Auto-reload is on unless RELOAD=0.

Production (the Docker image) runs uvicorn directly, without reload.
"""

import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.core.main:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
        reload=os.environ.get("RELOAD", "1") != "0",
    )
