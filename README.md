# Laboratorio RAG

Sistema de gestión para un laboratorio LIMS que combina una base de datos relacional PostgreSQL con búsqueda vectorial y un asistente basado en Gemini. Incluye una API web con interfaz para consultar información, generar SQL a partir de preguntas en lenguaje natural y trabajar con imágenes del laboratorio.

## Funcionalidades

- Gestión de información de investigadores, proyectos, protocolos, experimentos, muestras y resultados.
- Consultas en lenguaje natural: Gemini interpreta la solicitud, consulta el esquema y genera SQL para recuperar o crear registros.
- Búsqueda semántica en protocolos mediante embeddings de texto y pgvector.
- Búsqueda de imágenes por texto o por imagen usando embeddings CLIP.
- Registro opcional de consultas, resultados y evaluaciones.
- Ingesta de datos de demostración para poblar la base.

## Arquitectura

- **API e interfaz:** FastAPI en `api.py`; la página web está en `static/index.html`.
- **Base de datos:** PostgreSQL con la extensión `vector` de pgvector. El esquema está en `schema.sql`.
- **Embeddings de texto:** `all-MiniLM-L6-v2`, vectores normalizados de 384 dimensiones.
- **Embeddings de imagen y texto visual:** CLIP `openai/clip-vit-base-patch32`, vectores de 512 dimensiones.
- **Asistente y chunking semántico opcional:** Gemini (`gemini-embedding-001` para la función de embedding semántico y el modelo configurado para las consultas).

Para la ingesta habitual de protocolos se usa `sentence-aware`: se agrupan oraciones completas hasta un máximo configurado de 240 caracteres, y se calcula un embedding MiniLM por fragmento. También existe soporte para `fixed-size` y `semantic` en el código.

## Requisitos

- Python 3.12 (la imagen Docker usa `python:3.12-slim`).
- PostgreSQL con pgvector habilitado.
- Clave de API de Google AI para Gemini.
- Acceso a un modelo de embeddings MiniLM y a CLIP. Docker precarga ambos modelos durante la construcción de la imagen.

## Configuración

Crea un archivo `.env` en la raíz del proyecto con:

```dotenv
API_KEY=tu_clave_de_google_ai
API_KEY_DB=postgresql://usuario:clave@host:5432/base_de_datos
```

`API_KEY_DB` debe apuntar a PostgreSQL y el usuario necesita permisos para consultar y modificar las tablas. La base debe tener pgvector instalado; `schema.sql` crea la extensión con `CREATE EXTENSION IF NOT EXISTS vector`.

El modelo Gemini de consulta se puede cambiar con `GEMINI_MODEL` (por defecto `gemini-3.5-flash`). `MINILM_MODEL` y `CLIP_MODEL` permiten cambiar los identificadores de esos modelos.

## Ejecución local

Instala las dependencias:

```bash
python -m venv .venv
```

Activa el entorno virtual y ejecuta:

```bash
pip install -r requirements.txt
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Abre `http://localhost:8000` para usar la interfaz. La documentación interactiva de la API está en `http://localhost:8000/docs` y el estado del servicio en `http://localhost:8000/health`.

## Ejecución con Docker Compose

Con `.env` configurado:

```bash
docker compose up --build
```

La API queda disponible en `http://localhost:8000`. Docker Compose monta `data/imagenes_lab` dentro del contenedor para servir las imágenes de demostración.

## Esquema de base de datos

Aplica el esquema en la base configurada. Por ejemplo, con `psql`:

```bash
psql "$API_KEY_DB" -f schema.sql
```

## Carga de datos de demostración

Una vez aplicadas las tablas y configurada la conexión:

```bash
python ingesta_datos.py
```

La opción `--reset` vacía las tablas antes de insertar los datos de ejemplo. **Es destructiva para los datos existentes**:

```bash
python ingesta_datos.py --reset
```

## API principal

### `GET /`

Sirve la interfaz web.

### `GET /health`

Devuelve el estado del servicio:

```json
{"status": "ok"}
```

### `POST /preguntar`

Recibe una pregunta en JSON. Puede incluir una imagen como ruta o como base64, y permite registrar la consulta:

```json
{
  "pregunta": "¿Qué protocolo se usa para la extracción de ADN?",
  "registrar_consulta": false
}
```

Campos opcionales: `ruta_imagen`, `imagen_base64`, `modelo`, `id_investigador` y `registrar_consulta`.

### `POST /preguntar/imagen`

Recibe `multipart/form-data` con un archivo obligatorio `archivo` y campos opcionales `pregunta`, `modelo`, `id_investigador` y `registrar_consulta`.

### `GET /imagenes/archivo?ruta=...`

Sirve una imagen local usando una ruta relativa dentro del proyecto.

## Estructura del proyecto

```text
.
├── api.py                         # API FastAPI
├── ingesta_datos.py               # Datos de demostración
├── schema.sql                     # Esquema PostgreSQL y tablas vectoriales
├── Dockerfile
├── docker-compose.yml
├── Functions/
│   ├── Chunking.py                # Chunking semántico
│   ├── Conexion_Bases_De_Datos.py # Acceso a PostgreSQL, RAG y fragmentación
│   └── Embedding.py               # Gemini, MiniLM y CLIP
├── static/index.html              # Interfaz web
├── data/imagenes_lab/             # Imágenes de laboratorio
└── tests/                          # Pruebas automatizadas
```

## Pruebas

El proyecto incluye pruebas en `tests/test_rag_y_api.py`. Se pueden ejecutar con:

```bash
python -m unittest discover -s tests
```

Algunas pruebas requieren conexión a servicios externos, modelos descargados o una base configurada.

## Notas de seguridad

- No subas `.env` ni compartas claves de API o credenciales de base de datos. El archivo está excluido por `.gitignore`.
- `ingesta_datos.py --reset` elimina datos antes de poblar la base.
- La API permite CORS desde cualquier origen en su configuración actual. Ajusta `allow_origins` antes de exponer el servicio fuera de un entorno de desarrollo.
