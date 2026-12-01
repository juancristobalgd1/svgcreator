"""Backends de conversion imagen -> SVG para svgcreator.

Reproduce el flujo de inferencia del modelo baidu/Unlimited-SVG tal y como
lo documenta su model card: lienzo 2048x2048 en gris, prompt "<image> SVG:",
salida greedy y extraccion del SVG con validacion XML.
"""
from __future__ import annotations

import base64
import io
import os
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from PIL import Image, ImageOps

MODEL_ID = "baidu/Unlimited-SVG"
VLLM_MODEL_NAME = "Unlimited-SVG"
PROMPT = "<image> SVG:"
CANVAS = (2048, 2048)
MAX_NEW_TOKENS = 30000

_SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Compone los pixeles transparentes sobre blanco para que no salgan negros."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_image_png(image_bytes: bytes) -> bytes:
    """Normaliza la imagen: bordes EXIF, alpha sobre blanco y lienzo 2048x2048 gris."""
    with Image.open(io.BytesIO(image_bytes)) as image:
        padded = ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)),
            CANVAS,
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        )
    buffer = io.BytesIO()
    padded.save(buffer, format="PNG")
    return buffer.getvalue()


def extract_svg(raw: str) -> str:
    """Saca el primer SVG completo de la salida del modelo y valida el XML."""
    match = _SVG_RE.search(raw)
    if match is None:
        raise ValueError("El modelo no devolvio un SVG completo (salida truncada).")
    svg = match.group()
    try:
        ElementTree.fromstring(svg)
    except ElementTree.ParseError as error:
        raise ValueError(f"El SVG generado no es XML valido: {error}") from error
    return svg


class BaseBackend:
    name = "base"

    def convert(self, image_bytes: bytes, temperature: float = 0.0) -> tuple[str, dict]:
        raise NotImplementedError


class TransformersBackend(BaseBackend):
    """Carga baidu/Unlimited-SVG con transformers en este proceso.

    Requiere una GPU NVIDIA con soporte BF16, tal y como pide el model card.
    La decodificacion es greedy (el model card la recomienda); la temperatura
    se ignora en este modo.
    """

    name = "transformers"

    def __init__(self) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        model_path = snapshot_download(MODEL_ID)
        self._tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        options: dict = {"low_cpu_mem_usage": True}
        weights = list(Path(model_path).glob("model*.safetensors"))
        if len(weights) == 1:
            with safe_open(weights[0], framework="pt", device="cpu") as shard:
                metadata = shard.metadata()
            if metadata is None:
                options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}

        self._model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            **options,
        ).eval().cuda()

        original_generate = self._model.generate

        def generate(*args, **kwargs):
            kwargs.pop("temperature", None)
            kwargs.update(
                max_new_tokens=MAX_NEW_TOKENS,
                no_repeat_ngram_size=0,
                repetition_penalty=1,
                do_sample=False,
            )
            return original_generate(*args, **kwargs)

        self._model.generate = generate

    def convert(self, image_bytes: bytes, temperature: float = 0.0) -> tuple[str, dict]:
        torch = self._torch
        started = time.perf_counter()
        prepared = prepare_image_png(image_bytes)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.png"
            path.write_bytes(prepared)
            with torch.inference_mode():
                raw = self._model.infer(
                    self._tokenizer,
                    prompt=PROMPT,
                    image_file=str(path),
                    output_path=directory,
                    base_size=CANVAS[0],
                    image_size=CANVAS[1],
                    crop_mode=False,
                    eval_mode=True,
                )
        svg = extract_svg(raw)
        return svg, {"elapsed_ms": int((time.perf_counter() - started) * 1000)}


class VLLMBackend(BaseBackend):
    """Contra un servidor vLLM compatible con la API de OpenAI.

    Arranca el servidor tal y como indica el model card y apunta
    SVGCREATOR_VLLM_URL a su endpoint /v1. Este modo si respeta la
    temperatura del model card (baja para diagramas, alta para fotos).
    """

    name = "vllm"

    def __init__(self) -> None:
        from openai import OpenAI

        self._client = OpenAI(
            base_url=os.getenv("SVGCREATOR_VLLM_URL", "http://127.0.0.1:10000/v1"),
            api_key="EMPTY",
            timeout=6000,
        )

    def convert(self, image_bytes: bytes, temperature: float = 0.0) -> tuple[str, dict]:
        started = time.perf_counter()
        prepared = prepare_image_png(image_bytes)
        url = "data:image/png;base64," + base64.b64encode(prepared).decode("ascii")
        response = self._client.chat.completions.create(
            model=VLLM_MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": url}},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
            temperature=temperature,
            top_p=1,
            max_tokens=MAX_NEW_TOKENS,
            extra_body={"top_k": 0, "repetition_penalty": 1},
        )
        raw = response.choices[0].message.content or ""
        svg = extract_svg(raw)
        return svg, {"elapsed_ms": int((time.perf_counter() - started) * 1000)}


class MockBackend(BaseBackend):
    """Backend de demostracion sin GPU: devuelve un SVG de prueba valido.

    Sirve para desarrollar y probar la interfaz sin descargar los 19 GB del
    modelo. Nunca lo uses en produccion.
    """

    name = "mock"

    def convert(self, image_bytes: bytes, temperature: float = 0.0) -> tuple[str, dict]:
        started = time.perf_counter()
        with Image.open(io.BytesIO(image_bytes)) as image:
            width, height = image.size
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" '
            'width="512" height="512">'
            '<rect width="512" height="512" rx="48" fill="#f4f4f5"/>'
            '<circle cx="256" cy="216" r="104" fill="none" stroke="#5b5bd6" stroke-width="14"/>'
            '<path d="M148 384 L364 384" stroke="#18181b" stroke-width="14" stroke-linecap="round"/>'
            '<text x="256" y="452" text-anchor="middle" font-family="monospace" '
            'font-size="34" fill="#52525b">svgcreator</text>'
            f"<!-- demo: la imagen real mediria {width}x{height} px -->"
            "</svg>"
        )
        return svg, {"elapsed_ms": int((time.perf_counter() - started) * 1000), "demo": True}


def build_backend(kind: str) -> BaseBackend:
    kind = (kind or "transformers").strip().lower()
    if kind == "transformers":
        return TransformersBackend()
    if kind == "vllm":
        return VLLMBackend()
    if kind == "mock":
        return MockBackend()
    raise ValueError(f"Backend desconocido: {kind}")
