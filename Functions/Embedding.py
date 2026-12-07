import io
import mimetypes
import os
import threading
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv ()
client = genai.Client(api_key = os.getenv("API_KEY"))

_CLIP_CACHE: dict[str, tuple[object, object]] = {}
_MINILM_CACHE: dict[str, object] = {}
_MODEL_LOCK = threading.RLock()


def _obtener_minilm():
    """Carga de forma perezosa el modelo SentenceTransformer (all-MiniLM-L6-v2, 384 dims)."""
    model_id = os.getenv("MINILM_MODEL", "all-MiniLM-L6-v2")
    with _MODEL_LOCK:
        if model_id not in _MINILM_CACHE:
            from sentence_transformers import SentenceTransformer

            try:
                _MINILM_CACHE[model_id] = SentenceTransformer(model_id, local_files_only=True)
            except Exception:
                _MINILM_CACHE[model_id] = SentenceTransformer(model_id)
        return _MINILM_CACHE[model_id]


def _obtener_clip():
    """Carga de forma perezosa el modelo y procesador CLIP (512 dimensiones)."""
    model_id = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")
    with _MODEL_LOCK:
        if model_id not in _CLIP_CACHE:
            from transformers import CLIPModel, CLIPProcessor

            try:
                processor = CLIPProcessor.from_pretrained(model_id, local_files_only=True)
                model = CLIPModel.from_pretrained(model_id, local_files_only=True)
            except Exception:
                processor = CLIPProcessor.from_pretrained(model_id)
                model = CLIPModel.from_pretrained(model_id)
            model.eval()
            _CLIP_CACHE[model_id] = (model, processor)
        return _CLIP_CACHE[model_id]


def _extraer_y_normalizar_clip(salida) -> list[float]:
    """Extrae el tensor proyectado (compatible con transformers 4.x/5.x) y lo normaliza L2."""
    import torch

    tensor = getattr(salida, "pooler_output", salida)
    norma = tensor.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
    normalizado = tensor / norma
    return [float(x) for x in normalizado[0].detach().cpu().tolist()]


def leer_imagen_bytes_y_mime(imagen: bytes | bytearray | memoryview | str | os.PathLike[str]) -> tuple[bytes, str]:
    """Lee una imagen desde ruta o bytes y determina su MIME type real."""
    from PIL import Image

    if isinstance(imagen, (bytes, bytearray, memoryview)):
        raw = bytes(imagen)
        mime_adivinado = None
    elif isinstance(imagen, (str, os.PathLike)):
        ruta = Path(imagen)
        if not ruta.is_file():
            raise FileNotFoundError(f"No se encontró el archivo de imagen: {ruta}")
        raw = ruta.read_bytes()
        mime_adivinado, _ = mimetypes.guess_type(str(ruta))
    else:
        raise TypeError("La imagen debe ser una ruta (str/Path) o bytes.")

    with Image.open(io.BytesIO(raw)) as img:
        img.verify()
        formato = (img.format or "").upper()

    mapa_mimes = {
        "JPEG": "image/jpeg",
        "JPG": "image/jpeg",
        "PNG": "image/png",
        "WEBP": "image/webp",
        "GIF": "image/gif",
        "BMP": "image/bmp",
        "TIFF": "image/tiff",
    }
    mime = mapa_mimes.get(formato) or mime_adivinado or "image/jpeg"
    return raw, mime


def crear_vector_de_oracion (oracion : str, dimensionalidad: int = 768):
    """Genera un embedding vectorial para el texto dado usando la dimensionalidad indicada."""
    response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=oracion,
    config= types.EmbedContentConfig(
        output_dimensionality=dimensionalidad
    ))

    vector = response.embeddings[0].values
    return vector


def crear_vector_minilm(texto: str) -> list[float]:
    """Genera un embedding normalizado de 384 dimensiones usando all-MiniLM-L6-v2."""
    modelo = _obtener_minilm()
    vector = modelo.encode(texto, normalize_embeddings=True)
    return [float(x) for x in vector.tolist()]


def crear_vector_clip_texto(texto: str) -> list[float]:
    """Genera un embedding CLIP (512 dims) a partir de texto para buscar en columnas de imagen."""
    import torch

    model, processor = _obtener_clip()
    inputs = processor(text=[texto], padding=True, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        salida = model.get_text_features(**inputs)
    return _extraer_y_normalizar_clip(salida)


def crear_vector_clip_imagen(imagen: bytes | bytearray | memoryview | str | os.PathLike[str]) -> list[float]:
    """Genera un embedding CLIP (512 dims) a partir de una imagen (ruta o bytes)."""
    import torch
    from PIL import Image

    raw, _ = leer_imagen_bytes_y_mime(imagen)
    model, processor = _obtener_clip()
    with Image.open(io.BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        inputs = processor(images=rgb, return_tensors="pt")
    with torch.inference_mode():
        salida = model.get_image_features(**inputs)
    return _extraer_y_normalizar_clip(salida)