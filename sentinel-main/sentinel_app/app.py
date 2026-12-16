"""Punto de entrada principal de SENTINEL (FastAPI en /docs y /api/v1, Gradio en /)."""
from __future__ import annotations

import os
import gradio as gr

from sentinel.api import app as fastapi_app
from sentinel.ui import CUSTOM_CSS, create_gradio_app

demo = create_gradio_app()
app = gr.mount_gradio_app(fastapi_app, demo, path="/", css=CUSTOM_CSS)

if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("SENTINEL_HOST", "127.0.0.1")
    port = int(os.environ.get("SENTINEL_PORT", "7860"))
    uvicorn.run(app, host=host, port=port)
