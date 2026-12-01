# svgcreator

Sube una imagen, recibe su **SVG vectorial editable**. Copia el código o descarga el archivo. Interfaz web minimalista, responsive y 100 % local: ni claves de API ni servicios de terceros.

El motor es [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG), el modelo multimodal de Baidu (basado en DeepSeek-OCR, MoE de ~0,5 B parámetros activos) que convierte cualquier imagen en SVG estructurado. Licencia MIT tanto el modelo como este repo.

## Qué trae

- **App web en un solo archivo** (`frontend/index.html`): arrastrar y soltar, pegar con Ctrl+V, vista previa original/SVG lado a lado, pestaña de código, copiar y descargar `.svg`, toasts y microinteracciones.
- **Backend FastAPI** (`backend/`) con tres modos, elegidos con `SVGCREATOR_BACKEND`:
  - `mock`: SVG de demostración, para desarrollar sin GPU (modo por defecto).
  - `transformers`: carga el modelo en este proceso (GPU NVIDIA con BF16).
  - `vllm`: contra un servidor vLLM compatible con la API de OpenAI.
- El preprocesado y el prompt reproducen exactamente la receta del model card: imagen sobre lienzo 2048×2048 gris, prompt `<image> SVG:`, hasta 30.000 tokens, extracción y validación XML del SVG.

## Arranque rápido (sin GPU)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --port 8787
```

Abre `http://localhost:8787`: la app funciona de principio a fin con SVGs de demostración.

## Con el modelo real (GPU NVIDIA)

Requisitos del model card: x86-64 Linux, driver NVIDIA y una GPU con soporte BF16. La primera ejecución descarga los pesos (~19 GB) a la caché de Hugging Face.

```bash
cd backend
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt -r requirements-gpu.txt
SVGCREATOR_BACKEND=transformers SVGCREATOR_PRELOAD=1 \
  .venv/bin/uvicorn main:app --port 8787
```

### Modo vLLM (más rápido, respeta la temperatura)

Arranca primero el servidor de vLLM tal y como indica el [model card](https://huggingface.co/baidu/Unlimited-SVG#vllm) (puerto 10000, sin tiling, 2048×2048), y luego:

```bash
uv pip install --python .venv/bin/python -r requirements-vllm.txt
SVGCREATOR_BACKEND=vllm .venv/bin/uvicorn main:app --port 8787
```

## Configuración

| Variable | Defecto | Qué hace |
|---|---|---|
| `SVGCREATOR_BACKEND` | `mock` | `mock`, `transformers` o `vllm` |
| `SVGCREATOR_MAX_MB` | `20` | Tamaño máximo de subida |
| `SVGCREATOR_VLLM_URL` | `http://127.0.0.1:10000/v1` | Endpoint del servidor vLLM |
| `SVGCREATOR_PRELOAD` | vacío | `1` precarga el modelo al arrancar |

## La temperatura

Del model card: con imágenes de geometría exacta (CAD, diagramas, iconos) usa temperatura baja (0–0,3); con fotos y escenas naturales, súbela (0,5–0,8) para evitar bucles repetitivos. La interfaz lo traduce en tres modos: **Preciso** (0), **Equilibrado** (0,4) y **Orgánico** (0,7). Con el backend `transformers` la decodificación es greedy y la temperatura se ignora; con `vllm` se aplica.

## Notas

- Sin GPU no hay conversión real: el modo `mock` existe para desarrollo y pruebas de interfaz.
- El modelo es greedy por defecto y la salida puede quedar truncada en imágenes muy complejas; el backend lo detecta y devuelve un error claro (HTTP 422).
- El puerto de la API está bajo `/api/*` (`/api/health`, `/api/convert`, `/api/docs`); el resto sirve la interfaz.

## Créditos

Modelo [Unlimited SVG Works](https://unlimited-svg.github.io/) de Baidu ERNIE, Multimodal Team, sobre DeepSeek-OCR. Este repo es un envoltorio de servicio independiente y no está afiliado a Baidu.
