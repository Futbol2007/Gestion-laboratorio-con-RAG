import base64
import binascii
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from google.genai.errors import APIError
from PIL import UnidentifiedImageError
from pydantic import BaseModel, Field

from Functions.Conexion_Bases_De_Datos import buscar_por_mensaje_detallado

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
STATIC_INDEX = BASE_DIR / "static" / "index.html"
_IMAGEN_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}

app = FastAPI(
    title="Laboratorio RAG API",
    description="API para consultar o crear registros en PostgreSQL (SQL, MiniLM, CLIP y Gemini multimodal).",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/data", StaticFiles(directory=str(DATA_DIR)), name="data")


class PreguntaRequest(BaseModel):
    """Cuerpo JSON para enviar preguntas o instrucciones de creación al asistente RAG."""

    pregunta: str = Field(..., min_length=1, description="Pregunta o instrucción en lenguaje natural.")
    ruta_imagen: str | None = Field(default=None, description="Ruta local opcional a una imagen.")
    imagen_base64: str | None = Field(default=None, description="Imagen opcional en base64 o data URL.")
    modelo: str | None = Field(default=None, description="Modelo Gemini opcional.")
    id_investigador: int | None = Field(default=None, description="ID opcional del investigador.")
    registrar_consulta: bool = Field(default=False, description="Si es True, registra la consulta en BD.")


class ImagenResultado(BaseModel):
    """Metadatos de una imagen encontrada para mostrar en el cliente."""

    ruta: str
    url: str
    descripcion: str | None = None


class RespuestaResponse(BaseModel):
    """Respuesta devuelta por los endpoints de consulta."""

    pregunta: str
    respuesta: str
    imagenes: list[ImagenResultado] = Field(default_factory=list)


def _decodificar_imagen_base64(contenido: str) -> bytes:
    """Decodifica una cadena base64 (con o sin prefijo data:image/...;base64,)."""
    crudo = contenido.strip()
    if "," in crudo and crudo.lower().startswith("data:"):
        crudo = crudo.split(",", 1)[1]
    try:
        return base64.b64decode(crudo, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("La cadena imagen_base64 no es un base64 válido.") from exc


async def _ejecutar_consulta_api(
    *,
    contexto: str,
    ruta_imagen: str | None = None,
    imagen: bytes | None = None,
    modelo: str | None = None,
    id_investigador: int | None = None,
    registrar_consulta: bool = False,
) -> dict:
    """Ejecuta buscar_por_mensaje_detallado en threadpool traduciendo errores a HTTP."""
    try:
        return await run_in_threadpool(
            buscar_por_mensaje_detallado,
            contexto=contexto,
            ruta_imagen=ruta_imagen,
            imagen=imagen,
            modelo=modelo,
            id_investigador=id_investigador,
            registrar_consulta=registrar_consulta,
        )
    except (FileNotFoundError, ValueError, TypeError, UnidentifiedImageError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except APIError as exc:
        codigo = exc.code if isinstance(exc.code, int) and 400 <= exc.code < 600 else 502
        raise HTTPException(status_code=codigo, detail=f"Error de Gemini API: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error al procesar la solicitud: {exc}") from exc


@app.get("/", response_class=HTMLResponse)
async def inicio():
    """Sirve la interfaz web para consultar el laboratorio RAG y visualizar imágenes."""
    if STATIC_INDEX.is_file():
        return HTMLResponse(content=STATIC_INDEX.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Laboratorio RAG API activa</h1>")


@app.get("/health")
async def health():
    """Verifica que el servicio API esté activo."""
    return {"status": "ok"}


@app.get("/imagenes/archivo")
async def servir_imagen_local(ruta: str = Query(..., description="Ruta relativa de imagen dentro del proyecto.")):
    """Sirve de forma segura un archivo de imagen local almacenado dentro del proyecto."""
    candidata = Path(ruta)
    if candidata.is_absolute():
        raise HTTPException(status_code=403, detail="Solo se permiten rutas relativas al proyecto.")

    resuelta = (BASE_DIR / candidata).resolve()
    if not resuelta.is_relative_to(BASE_DIR):
        raise HTTPException(status_code=403, detail="Acceso denegado fuera del directorio del proyecto.")
    if resuelta.suffix.lower() not in _IMAGEN_EXTS:
        raise HTTPException(status_code=400, detail="El archivo solicitado no es una imagen válida.")
    if not resuelta.is_file():
        raise HTTPException(status_code=404, detail="Imagen no encontrada.")

    return FileResponse(resuelta)


@app.post("/preguntar", response_model=RespuestaResponse)
async def preguntar(payload: PreguntaRequest):
    """Recibe una pregunta en JSON (con imagen opcional) y devuelve respuesta e imágenes."""
    pregunta_limpia = payload.pregunta.strip()
    if not pregunta_limpia:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")

    imagen_bytes: bytes | None = None
    if payload.imagen_base64 and payload.imagen_base64.strip():
        try:
            imagen_bytes = _decodificar_imagen_base64(payload.imagen_base64)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    resultado = await _ejecutar_consulta_api(
        contexto=pregunta_limpia,
        ruta_imagen=payload.ruta_imagen,
        imagen=imagen_bytes,
        modelo=payload.modelo,
        id_investigador=payload.id_investigador,
        registrar_consulta=payload.registrar_consulta,
    )
    return RespuestaResponse(
        pregunta=pregunta_limpia,
        respuesta=resultado["respuesta"],
        imagenes=[ImagenResultado(**img) for img in resultado.get("imagenes", [])],
    )


@app.post("/preguntar/imagen", response_model=RespuestaResponse)
async def preguntar_con_imagen(
    pregunta: str = Form(default=""),
    archivo: UploadFile = File(...),
    modelo: str | None = Form(default=None),
    id_investigador: int | None = Form(default=None),
    registrar_consulta: bool = Form(default=False),
):
    """Recibe una imagen por multipart/form-data junto con una pregunta opcional y devuelve respuesta e imágenes."""
    imagen_bytes = await archivo.read()
    if not imagen_bytes:
        raise HTTPException(status_code=400, detail="El archivo de imagen está vacío.")

    pregunta_texto = pregunta.strip()
    resultado = await _ejecutar_consulta_api(
        contexto=pregunta_texto,
        imagen=imagen_bytes,
        modelo=modelo,
        id_investigador=id_investigador,
        registrar_consulta=registrar_consulta,
    )
    return RespuestaResponse(
        pregunta=pregunta_texto or "Análisis de imagen adjunta",
        respuesta=resultado["respuesta"],
        imagenes=[ImagenResultado(**img) for img in resultado.get("imagenes", [])],
    )


if __name__ == "__main__":
    import uvicorn

    puerto = int(os.getenv("PORT", "8000"))
    uvicorn.run("api:app", host="0.0.0.0", port=puerto, reload=False)
