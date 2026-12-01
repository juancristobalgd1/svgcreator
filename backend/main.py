"""API de svgcreator: sube una imagen, recibe su SVG.

Arranque:
    SVGCREATOR_BACKEND=mock uvicorn main:app --port 8787   # sin GPU
    SVGCREATOR_BACKEND=transformers uvicorn main:app --port 8787  # GPU NVIDIA
    SVGCREATOR_BACKEND=vllm uvicorn main:app --port 8787   # servidor vLLM
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from inference import build_backend

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("svgcreator")

BACKEND_NAME = os.getenv("SVGCREATOR_BACKEND", "mock").strip().lower()
MAX_MB = int(os.getenv("SVGCREATOR_MAX_MB", "20"))
ALLOWED_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")

app = FastAPI(title="svgcreator", docs_url="/api/docs", redoc_url=None)
_state = {"engine": None, "error": None}
_lock = threading.Lock()


def get_engine():
    with _lock:
        if _state["error"] is not None:
            raise HTTPException(503, f"El motor no esta disponible: {_state['error']}")
        if _state["engine"] is None:
            try:
                _state["engine"] = build_backend(BACKEND_NAME)
                log.info("Backend %s cargado", BACKEND_NAME)
            except Exception as error:  # noqa: BLE001
                _state["error"] = str(error)
                log.exception("Fallo al cargar el backend %s", BACKEND_NAME)
                raise HTTPException(503, f"No se pudo cargar el modelo: {error}") from error
        return _state["engine"]


@app.on_event("startup")
def preload() -> None:
    if os.getenv("SVGCREATOR_PRELOAD", "").lower() in ("1", "true", "yes"):
        threading.Thread(target=get_engine, daemon=True).start()


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "backend": BACKEND_NAME,
        "ready": _state["engine"] is not None,
        "error": _state["error"],
    }


@app.post("/api/convert")
async def convert(
    file: UploadFile = File(...),
    temperature: float = Form(0.0),
):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, "Formato no admitido. Sube PNG, JPEG, WebP o GIF.")
    data = await file.read()
    if not data:
        raise HTTPException(400, "El archivo llega vacio.")
    if len(data) > MAX_MB * 1024 * 1024:
        raise HTTPException(413, f"La imagen supera el limite de {MAX_MB} MB.")
    temperature = max(0.0, min(float(temperature or 0.0), 1.0))
    engine = get_engine()
    try:
        svg, extra = engine.convert(data, temperature)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except HTTPException:
        raise
    except Exception as error:  # noqa: BLE001
        log.exception("Fallo la conversion")
        raise HTTPException(500, f"Fallo la conversion: {error}") from error
    return {"svg": svg, "backend": engine.name, **extra}


frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
