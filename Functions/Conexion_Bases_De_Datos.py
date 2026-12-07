import datetime
import decimal
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

import psycopg2
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

from Functions.Chunking import chunking_semantico
from Functions.Embedding import (
    crear_vector_clip_imagen,
    crear_vector_clip_texto,
    crear_vector_de_oracion,
    crear_vector_minilm,
    leer_imagen_bytes_y_mime,
)

load_dotenv()

client = genai.Client(api_key=os.getenv("API_KEY"))
db_url_api = os.getenv("API_KEY_DB")

conn = psycopg2.connect(db_url_api)
cur = conn.cursor()
_DB_LOCK = threading.RLock()

_SCHEMAS_EXCLUIDOS = ("pg_catalog", "information_schema", "neon_auth")
_COMANDO_PROHIBIDO_LECTURA_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|GRANT|REVOKE|"
    r"MERGE|CALL|DO|COPY|LOCK|VACUUM|REINDEX|CLUSTER|EXECUTE|PREPARE|DEALLOCATE|"
    r"COMMENT|SECURITY)\b",
    re.IGNORECASE,
)
_COMANDO_PROHIBIDO_CREACION_RE = re.compile(
    r"\b(UPDATE|DELETE|DROP|ALTER|TRUNCATE|REPLACE|GRANT|REVOKE|"
    r"MERGE|CALL|DO|COPY|LOCK|VACUUM|REINDEX|CLUSTER|EXECUTE|PREPARE|DEALLOCATE|"
    r"COMMENT|SECURITY|FUNCTION|PROCEDURE|TRIGGER|EXTENSION|ROLE|USER|DATABASE)\b",
    re.IGNORECASE,
)
_CREATE_PERMITIDO_RE = re.compile(
    r"^CREATE\s+(?:TEMP(?:ORARY)?\s+)?(?:TABLE|INDEX|UNIQUE\s+INDEX|SCHEMA)\b",
    re.IGNORECASE,
)
_ON_REF_ACTION_RE = re.compile(
    r"\bON\s+(?:DELETE|UPDATE)\s+(?:CASCADE|SET\s+NULL|SET\s+DEFAULT|RESTRICT|NO\s+ACTION)\b",
    re.IGNORECASE,
)
_SQL_LEXER_RE = re.compile(
    r"'(?:''|[^'])*'"
    r'|"(?:""|[^"])*"'
    r"|--[^\r\n]*"
    r"|/\*[\s\S]*?\*/"
    r"|'?\{\{EMBEDDING(?:_MINILM|_CLIP|_IMAGEN)?(?:[:|](?:(?!\}\}).)*)?\}\}'?"
)
_DOLLAR_QUOTE_RE = re.compile(r"\$[A-Za-z0-9_]*\$")
_EMBEDDING_PLACEHOLDER_RE = re.compile(
    r"'?\{\{(EMBEDDING_IMAGEN|EMBEDDING_CLIP|EMBEDDING_MINILM|EMBEDDING)"
    r"(?::((?:(?!\}\}|\|\d+\}\}).)*?))?(?:\|(\d+))?\}\}'?"
)
_VECTOR_DIM_RE = re.compile(r"^vector\((\d+)\)$")

_DESCRIPCION_MARCADORES_VECTOR = (
    "{{EMBEDDING_MINILM:texto}}::vector para vectores de texto de 384 dims con all-MiniLM-L6-v2; "
    "{{EMBEDDING:texto|DIMENSION}}::vector para embeddings Gemini de la dimensión indicada; "
    "{{EMBEDDING_CLIP:descripción visual}}::vector para buscar en columnas CLIP de imagen (512 dims); "
    "o {{EMBEDDING_IMAGEN}}::vector si el usuario adjuntó una imagen."
)

_HERRAMIENTA_SQL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="ejecutar_sql",
            description=(
                "Ejecuta una consulta PostgreSQL de solo lectura (SELECT o WITH ... SELECT). "
                f"Para búsqueda vectorial con pgvector usa: {_DESCRIPCION_MARCADORES_VECTOR}"
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "sql": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Consulta SQL válida en PostgreSQL (solo SELECT o WITH ... SELECT). "
                            "No incluyas columnas de tipo vector en el SELECT; úsalas solo para ordenar o filtrar."
                        ),
                    ),
                },
                required=["sql"],
            ),
        ),
        types.FunctionDeclaration(
            name="crear_en_bd",
            description=(
                "Crea nuevos registros o nuevas tablas/índices en PostgreSQL "
                "(solo una sentencia INSERT INTO ... [RETURNING *], CREATE TABLE o CREATE INDEX; "
                "no permite UPDATE, DELETE ni DROP). "
                f"También admite marcadores vectoriales: {_DESCRIPCION_MARCADORES_VECTOR}"
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "sql": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Sentencia SQL de creación válida en PostgreSQL (INSERT INTO ... RETURNING * "
                            "o CREATE TABLE / CREATE INDEX)."
                        ),
                    ),
                },
                required=["sql"],
            ),
        ),
    ]
)

def crear_producto (nombre_producto : str) -> int:
    cur.execute (
        "INSERT INTO producto (nombre_producto) VALUES (%s) RETURNING id_producto;",
        (nombre_producto, ),
    )
    id_producto = cur.fetchone()[0]
    conn.commit ()
    return id_producto

def insertar_descripcion (descripcion_str : str , id_producto:int ):
    chunks , oraciones = chunking_semantico (descripcion_str)
    for _ in range (0 , len(chunks)):
        cur.execute ("INSERT INTO chunking_producto (texto_chunk , id_producto , embedding) VALUES (%s , %s , %s);" , (oraciones[_] , id_producto , chunks[_]))
        conn.commit ()
        print ("Se ha insertado el chunking del producto con id_producto: " , id_producto , " y el texto_chunk: " , oraciones[_])

def _reconectar():
    """Abre una nueva conexión y cursor hacia PostgreSQL."""
    global conn, cur
    try:
        if conn is not None and not getattr(conn, "closed", 0):
            conn.close()
    except Exception:
        pass
    conn = psycopg2.connect(os.getenv("API_KEY_DB") or db_url_api)
    cur = conn.cursor()
    return conn, cur


def _asegurar_conexion():
    """Garantiza que la conexión esté activa y limpia cualquier transacción previa."""
    global conn, cur
    if conn is None or getattr(conn, "closed", 0):
        return _reconectar()
    try:
        conn.rollback()
    except (psycopg2.OperationalError, psycopg2.InterfaceError):
        return _reconectar()
    return conn, cur


def _ident_seguro(schema: str, tabla: str, columna: str | None = None) -> str:
    """Escapa identificadores PostgreSQL para componer consultas de metadatos de forma segura."""
    s = schema.replace('"', '""')
    t = tabla.replace('"', '""')
    if columna is None:
        return f'"{s}"."{t}"'
    c = columna.replace('"', '""')
    return f'"{s}"."{t}"."{c}"'


def _reemplazar_token_sql(match: re.Match[str]) -> str:
    texto = match.group(0)
    if texto.startswith("--") or texto.startswith("/*"):
        return " "
    return " __TOK__ "


def _preparar_y_enmascarar_sql(sql: str) -> tuple[str, str]:
    """Limpia fences/punto y coma final, bloquea dollar-quoting y enmascara literales."""
    if not sql or not sql.strip():
        raise ValueError("La consulta SQL está vacía.")

    limpio = sql.strip()
    if limpio.startswith("```"):
        limpio = re.sub(r"^```[a-zA-Z]*\s*", "", limpio)
        limpio = re.sub(r"\s*```$", "", limpio).strip()

    limpio = limpio.rstrip("; \t\r\n")
    if not limpio:
        raise ValueError("La consulta SQL está vacía.")

    if _DOLLAR_QUOTE_RE.search(limpio):
        raise ValueError("No se permiten bloques dollar-quoted en consultas dinámicas.")

    enmascarado = _SQL_LEXER_RE.sub(_reemplazar_token_sql, limpio).strip()
    if ";" in enmascarado:
        raise ValueError("Solo se permite una única sentencia SQL por llamada.")

    return limpio, enmascarado


def _validar_sql_solo_lectura(sql: str) -> str:
    """Valida que la consulta sea una única sentencia SELECT/WITH de solo lectura."""
    limpio, enmascarado = _preparar_y_enmascarar_sql(sql)

    match_inicio = re.match(r"^([A-Za-z_]+)\b", enmascarado)
    if not match_inicio or match_inicio.group(1).upper() not in ("SELECT", "WITH"):
        raise ValueError("Solo se permiten consultas de lectura (SELECT o WITH ... SELECT).")

    match_prohibido = _COMANDO_PROHIBIDO_LECTURA_RE.search(enmascarado)
    if match_prohibido:
        raise ValueError(
            f"Operación no permitida en consulta de solo lectura: {match_prohibido.group(1).upper()}."
        )

    return limpio


def _validar_sql_creacion(sql: str) -> str:
    """Valida que la sentencia sea únicamente de creación (INSERT o CREATE TABLE/INDEX/SCHEMA)."""
    limpio, enmascarado = _preparar_y_enmascarar_sql(sql)

    match_inicio = re.match(r"^([A-Za-z_]+)\b", enmascarado)
    verbo = match_inicio.group(1).upper() if match_inicio else ""

    if verbo == "CREATE":
        if not _CREATE_PERMITIDO_RE.match(enmascarado):
            raise ValueError(
                "Solo se permiten CREATE TABLE, CREATE INDEX o CREATE SCHEMA."
            )
        enmascarado_check = _ON_REF_ACTION_RE.sub(" ", enmascarado)
        match_prohibido = _COMANDO_PROHIBIDO_CREACION_RE.search(enmascarado_check)
    elif verbo in ("INSERT", "WITH"):
        if verbo == "WITH" and not re.search(r"\bINSERT\b", enmascarado, re.IGNORECASE):
            raise ValueError("Un CTE en creación debe ejecutar una sentencia INSERT.")
        match_prohibido = _COMANDO_PROHIBIDO_CREACION_RE.search(enmascarado) or (
            re.search(r"\bCREATE\b", enmascarado, re.IGNORECASE)
        )
    else:
        raise ValueError("Solo se permiten sentencias de creación (INSERT o CREATE TABLE/INDEX).")

    if match_prohibido:
        raise ValueError(
            f"Operación no permitida en creación: {match_prohibido.group(1).upper()}."
        )

    return limpio


def _expandir_embeddings_en_sql(
    sql: str,
    cache_vectores: dict[tuple[str, str, int], list[float]],
    imagen_bytes: bytes | None = None,
) -> tuple[str, tuple[str, ...] | None]:
    """Reemplaza marcadores {{EMBEDDING...}} por parámetros vectoriales seguros."""
    matches = list(_EMBEDDING_PLACEHOLDER_RE.finditer(sql))
    if not matches:
        return sql, None

    partes: list[str] = []
    params: list[str] = []
    pos = 0

    for match in matches:
        partes.append(sql[pos:match.start()].replace("%", "%%"))
        tipo_marcador = match.group(1)
        texto_busqueda = (match.group(2) or "").strip()
        dim_raw = match.group(3)

        if tipo_marcador == "EMBEDDING_IMAGEN":
            if imagen_bytes is None:
                raise ValueError(
                    "No se adjuntó ninguna imagen de entrada para usar {{EMBEDDING_IMAGEN}}."
                )
            if dim_raw and int(dim_raw) != 512:
                raise ValueError("{{EMBEDDING_IMAGEN}} genera vectores CLIP de 512 dimensiones.")
            clave = ("CLIP_IMG", "", 512)
            if clave not in cache_vectores:
                cache_vectores[clave] = crear_vector_clip_imagen(imagen_bytes)
        elif tipo_marcador == "EMBEDDING_CLIP":
            if not texto_busqueda:
                raise ValueError("El texto dentro de {{EMBEDDING_CLIP:...}} no puede estar vacío.")
            if dim_raw and int(dim_raw) != 512:
                raise ValueError("{{EMBEDDING_CLIP:...}} genera vectores CLIP de 512 dimensiones.")
            clave = ("CLIP_TXT", texto_busqueda, 512)
            if clave not in cache_vectores:
                cache_vectores[clave] = crear_vector_clip_texto(texto_busqueda)
        elif tipo_marcador == "EMBEDDING_MINILM":
            if not texto_busqueda:
                raise ValueError("El texto dentro de {{EMBEDDING_MINILM:...}} no puede estar vacío.")
            if dim_raw and int(dim_raw) != 384:
                raise ValueError("{{EMBEDDING_MINILM:...}} genera vectores de 384 dimensiones.")
            clave = ("MINILM", texto_busqueda, 384)
            if clave not in cache_vectores:
                cache_vectores[clave] = crear_vector_minilm(texto_busqueda)
        else:
            if not texto_busqueda:
                raise ValueError("El texto dentro de {{EMBEDDING:...}} no puede estar vacío.")
            dim = int(dim_raw) if dim_raw else 768
            if dim <= 0:
                raise ValueError(f"La dimensión del embedding debe ser positiva, recibido: {dim}.")
            clave = ("TEXT", texto_busqueda, dim)
            if clave not in cache_vectores:
                cache_vectores[clave] = crear_vector_de_oracion(texto_busqueda, dimensionalidad=dim)

        params.append(str(cache_vectores[clave]))
        partes.append("%s")
        pos = match.end()

    partes.append(sql[pos:].replace("%", "%%"))
    return "".join(partes), tuple(params)


def _serializar_valor(valor: Any, max_texto: int = 2000) -> Any:
    """Convierte tipos de PostgreSQL a valores JSON simples y compactos."""
    if valor is None or isinstance(valor, (bool, int, float)):
        return valor
    if isinstance(valor, decimal.Decimal):
        return float(valor)
    if isinstance(valor, (datetime.datetime, datetime.date, datetime.time)):
        return valor.isoformat()
    if isinstance(valor, uuid.UUID):
        return str(valor)
    if isinstance(valor, (bytes, bytearray, memoryview)):
        return f"<binario {len(valor)} bytes>"
    if isinstance(valor, (list, tuple)):
        if len(valor) > 20 and all(isinstance(x, (int, float)) for x in valor[:10]):
            return f"<vector({len(valor)}) omitido>"
        return [_serializar_valor(x, max_texto=max_texto) for x in valor[:50]]

    texto = str(valor)
    if len(texto) > 200 and texto.startswith("[") and texto.endswith("]"):
        return "<vector omitido>"
    if len(texto) > max_texto:
        return texto[:max_texto] + "... [truncado]"
    return texto


def _obtener_esquema_bd() -> str:
    """Inspecciona dinámicamente tablas, columnas, restricciones, vectores, modelos y estado de datos."""
    with _DB_LOCK:
        return _obtener_esquema_bd_interno()


def _obtener_esquema_bd_interno() -> str:
    for intento in range(2):
        _asegurar_conexion()
        try:
            cur.execute(
                """
                SELECT
                    n.nspname AS schema_name,
                    c.relname AS table_name,
                    c.relkind::text AS relkind,
                    a.attname AS column_name,
                    format_type(a.atttypid, a.atttypmod) AS data_type,
                    a.attnotnull AS is_not_null,
                    pg_get_expr(ad.adbin, ad.adrelid) AS default_expr
                FROM pg_attribute a
                JOIN pg_class c ON a.attrelid = c.oid
                JOIN pg_namespace n ON c.relnamespace = n.oid
                LEFT JOIN pg_attrdef ad ON ad.adrelid = a.attrelid AND ad.adnum = a.attnum
                WHERE a.attnum > 0
                  AND NOT a.attisdropped
                  AND c.relkind IN ('r', 'p', 'v', 'm')
                  AND n.nspname <> ALL(%s)
                  AND n.nspname NOT LIKE 'pg_%%'
                ORDER BY (n.nspname <> 'public'), n.nspname, c.relname, a.attnum;
                """,
                (list(_SCHEMAS_EXCLUIDOS),),
            )
            columnas_raw = cur.fetchall()

            if not columnas_raw:
                conn.rollback()
                return "No se encontraron tablas de usuario en la base de datos conectada."

            cur.execute(
                """
                SELECT
                    tc.table_schema,
                    tc.table_name,
                    tc.constraint_type,
                    kcu.column_name,
                    ccu.table_schema AS foreign_table_schema,
                    ccu.table_name AS foreign_table_name,
                    ccu.column_name AS foreign_column_name
                FROM information_schema.table_constraints AS tc
                JOIN information_schema.key_column_usage AS kcu
                  ON tc.constraint_name = kcu.constraint_name
                 AND tc.table_schema = kcu.table_schema
                LEFT JOIN information_schema.constraint_column_usage AS ccu
                  ON ccu.constraint_name = tc.constraint_name
                 AND ccu.constraint_schema = tc.table_schema
                WHERE tc.constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY')
                  AND tc.table_schema <> ALL(%s)
                  AND tc.table_schema NOT LIKE 'pg_%%';
                """,
                (list(_SCHEMAS_EXCLUIDOS),),
            )
            constraints_raw = cur.fetchall()

            cur.execute(
                """
                SELECT
                    n.nspname AS schema_name,
                    c.relname AS table_name,
                    con.contype::text AS contype,
                    pg_get_constraintdef(con.oid) AS condef
                FROM pg_constraint con
                JOIN pg_class c ON con.conrelid = c.oid
                JOIN pg_namespace n ON c.relnamespace = n.oid
                WHERE con.contype IN ('c', 'u')
                  AND n.nspname <> ALL(%s)
                  AND n.nspname NOT LIKE 'pg_%%'
                ORDER BY n.nspname, c.relname, con.contype;
                """,
                (list(_SCHEMAS_EXCLUIDOS),),
            )
            reglas_raw = cur.fetchall()
            conn.rollback()
            break
        except (psycopg2.OperationalError, psycopg2.InterfaceError):
            if intento == 1:
                raise
            _reconectar()

    pks: dict[tuple[str, str], set[str]] = {}
    fks: dict[tuple[str, str, str], str] = {}
    for schema, tabla, tipo_c, col, f_schema, f_tabla, f_col in constraints_raw:
        if tipo_c == "PRIMARY KEY":
            pks.setdefault((schema, tabla), set()).add(col)
        elif tipo_c == "FOREIGN KEY" and f_tabla and f_col:
            fks[(schema, tabla, col)] = f"{f_schema}.{f_tabla}.{f_col}"

    reglas_tabla: dict[tuple[str, str], list[str]] = {}
    for schema, tabla, _contype, condef in reglas_raw:
        reglas_tabla.setdefault((schema, tabla), []).append(condef)

    tablas: dict[tuple[str, str], dict[str, Any]] = {}
    for schema, tabla, relkind, col, data_type, is_not_null, default_expr in columnas_raw:
        clave = (schema, tabla)
        info = tablas.setdefault(clave, {"relkind": str(relkind).strip(), "columnas": []})
        info["columnas"].append((col, data_type, bool(is_not_null), default_expr))

    tablas_base = [k for k, v in tablas.items() if v["relkind"] in ("r", "p")]
    estado_datos: dict[tuple[str, str], bool] = {}
    if 0 < len(tablas_base) <= 50:
        unions = []
        for schema, tabla in tablas_base:
            etiqueta = f"{schema}.{tabla}".replace("'", "''")
            unions.append(
                f"SELECT '{etiqueta}' AS tabla, EXISTS(SELECT 1 FROM {_ident_seguro(schema, tabla)}) AS con_datos"
            )
        try:
            _asegurar_conexion()
            cur.execute(" UNION ALL ".join(unions) + ";")
            for nombre_full, con_datos in cur.fetchall():
                s, t = nombre_full.split(".", 1)
                estado_datos[(s, t)] = bool(con_datos)
            conn.rollback()
        except psycopg2.Error:
            conn.rollback()

    # Detecta modelo de embedding declarado o almacenado en tablas con columna 'modelo'
    modelos_tabla: dict[tuple[str, str], list[str]] = {}
    for clave, info in tablas.items():
        schema, tabla = clave
        tiene_vector = any(dt.startswith("vector") for _c, dt, _nn, _df in info["columnas"])
        col_modelo = next((c for c in info["columnas"] if c[0] == "modelo"), None)
        if not tiene_vector or col_modelo is None:
            continue
        encontrados: list[str] = []
        if estado_datos.get(clave, False):
            try:
                _asegurar_conexion()
                cur.execute(
                    f'SELECT DISTINCT "modelo" FROM {_ident_seguro(schema, tabla)} '
                    'WHERE "modelo" IS NOT NULL LIMIT 3;'
                )
                encontrados = [str(r[0]) for r in cur.fetchall() if r[0]]
                conn.rollback()
            except psycopg2.Error:
                conn.rollback()
        if not encontrados and col_modelo[3]:
            match_lit = re.match(r"^'([^']+)'", str(col_modelo[3]))
            if match_lit:
                encontrados = [match_lit.group(1)]
        if encontrados:
            modelos_tabla[clave] = encontrados

    lineas: list[str] = []
    for (schema, tabla), info in tablas.items():
        tipo_txt = " (vista)" if info["relkind"] in ("v", "m") else ""
        if (schema, tabla) in estado_datos:
            estado_txt = " [con datos]" if estado_datos[(schema, tabla)] else " [vacía]"
        else:
            estado_txt = ""
        lineas.append(f"Tabla {schema}.{tabla}{tipo_txt}{estado_txt}:")

        modelos_detectados = modelos_tabla.get((schema, tabla), [])
        modelos_lower = " ".join(m.lower() for m in modelos_detectados)

        for col, data_type, is_not_null, default_expr in info["columnas"]:
            etiquetas: list[str] = []
            if col in pks.get((schema, tabla), set()):
                etiquetas.append("PK")
            if (schema, tabla, col) in fks:
                etiquetas.append(f"FK -> {fks[(schema, tabla, col)]}")

            if default_expr:
                if "nextval(" in str(default_expr):
                    etiquetas.append("auto")
                else:
                    etiquetas.append(f"default={default_expr}")
            elif is_not_null and col not in pks.get((schema, tabla), set()):
                etiquetas.append("NOT NULL")

            match_dim = _VECTOR_DIM_RE.match(data_type)
            dim_resuelta: int | None = None
            if match_dim:
                dim_resuelta = int(match_dim.group(1))
                etiquetas.append(f"VECTOR dim={dim_resuelta}")
            elif data_type == "vector":
                if estado_datos.get((schema, tabla), True):
                    try:
                        _asegurar_conexion()
                        col_q = col.replace('"', '""')
                        cur.execute(
                            f'SELECT vector_dims("{col_q}") FROM {_ident_seguro(schema, tabla)} '
                            f'WHERE "{col_q}" IS NOT NULL LIMIT 1;'
                        )
                        fila_dim = cur.fetchone()
                        if fila_dim and fila_dim[0]:
                            dim_resuelta = int(fila_dim[0])
                        conn.rollback()
                    except psycopg2.Error:
                        conn.rollback()
                etiquetas.append(f"VECTOR dim={dim_resuelta}" if dim_resuelta else "VECTOR")

            if dim_resuelta == 512 and (
                "clip" in modelos_lower
                or any(pista in f"{tabla}.{col}".lower() for pista in ("imagen", "img", "clip"))
            ):
                etiquetas.append("CLIP")
            elif dim_resuelta == 384 and (
                "minilm" in modelos_lower
                or (not modelos_detectados and col in ("vector_texto",))
            ):
                etiquetas.append("MINILM")

            if dim_resuelta and modelos_detectados:
                etiquetas.append(f"modelo={','.join(modelos_detectados)}")

            sufijo = f" [{' | '.join(etiquetas)}]" if etiquetas else ""
            lineas.append(f"  - {col}: {data_type}{sufijo}")

        reglas = reglas_tabla.get((schema, tabla), [])
        if reglas:
            lineas.append(f"  Reglas: {'; '.join(reglas)}")

    return "\n".join(lineas)


def _ejecutar_sql_en_bd(
    sql_limpio: str,
    params: tuple[str, ...] | None,
    *,
    solo_lectura: bool,
    max_filas: int,
    es_ddl_create: bool = False,
) -> dict[str, Any]:
    """Ejecuta de forma thread-safe una sentencia validada (lectura o creación) con reintento."""
    with _DB_LOCK:
        for intento in range(2):
            _asegurar_conexion()
            try:
                if solo_lectura:
                    cur.execute("SET TRANSACTION READ ONLY;")
                cur.execute("SET LOCAL statement_timeout = '10000';")
                if params is not None:
                    cur.execute(sql_limpio, params)
                else:
                    cur.execute(sql_limpio)

                columnas = [desc[0] for desc in cur.description] if cur.description else []
                filas_raw = (
                    cur.fetchmany(max_filas + 1 if solo_lectura else max_filas)
                    if columnas
                    else []
                )
                filas_afectadas = cur.rowcount

                if solo_lectura:
                    conn.rollback()
                    truncado = len(filas_raw) > max_filas
                    filas_a_enviar = filas_raw[:max_filas]
                else:
                    conn.commit()
                    truncado = False
                    filas_a_enviar = filas_raw

                filas_serializadas = [
                    [_serializar_valor(celda) for celda in fila]
                    for fila in filas_a_enviar
                ]
                resultado: dict[str, Any] = {
                    "columnas": columnas,
                    "filas": filas_serializadas,
                    "total_filas_devueltas": len(filas_serializadas),
                }
                if solo_lectura:
                    resultado["truncado"] = truncado
                else:
                    resultado["ok"] = True
                    resultado["filas_afectadas"] = filas_afectadas
                    if es_ddl_create:
                        resultado["esquema_actualizado"] = _obtener_esquema_bd()
                return resultado
            except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
                if intento == 1:
                    return {"error": f"Error de conexión a PostgreSQL: {exc}"}
                _reconectar()
            except psycopg2.Error as exc:
                try:
                    conn.rollback()
                except Exception:
                    pass
                return {"error": f"Error SQL: {exc}"}

    return {"error": "No fue posible ejecutar la operación en PostgreSQL."}


def _ejecutar_sql_lectura(
    sql: str,
    cache_vectores: dict[tuple[str, str, int], list[float]],
    max_filas: int = 50,
    imagen_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Valida y ejecuta una consulta SELECT/WITH en transacción de solo lectura."""
    try:
        sql_limpio = _validar_sql_solo_lectura(sql)
        sql_final, params = _expandir_embeddings_en_sql(
            sql_limpio, cache_vectores, imagen_bytes=imagen_bytes
        )
    except Exception as exc:
        return {"error": str(exc)}

    return _ejecutar_sql_en_bd(
        sql_final, params, solo_lectura=True, max_filas=max_filas
    )


def _ejecutar_sql_creacion(
    sql: str,
    cache_vectores: dict[tuple[str, str, int], list[float]],
    max_filas: int = 50,
    imagen_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Valida y ejecuta una sentencia de creación (INSERT o CREATE TABLE/INDEX) haciendo commit."""
    try:
        sql_limpio = _validar_sql_creacion(sql)
        sql_final, params = _expandir_embeddings_en_sql(
            sql_limpio, cache_vectores, imagen_bytes=imagen_bytes
        )
    except Exception as exc:
        return {"error": str(exc)}

    es_ddl_create = bool(re.match(r"^\s*CREATE\b", sql_limpio, re.IGNORECASE))
    return _ejecutar_sql_en_bd(
        sql_final,
        params,
        solo_lectura=False,
        max_filas=max_filas,
        es_ddl_create=es_ddl_create,
    )


def _dividir_texto_en_chunks(
    texto: str,
    estrategia: str = "sentence-aware",
    max_caracteres: int = 450,
    tolerancia: float = 0.55,
) -> list[str]:
    """Divide un texto en fragmentos usando fixed-size, sentence-aware o semantic."""
    limpio = (texto or "").strip()
    if not limpio:
        raise ValueError("El texto a fragmentar no puede estar vacío.")

    if estrategia == "semantic":
        _vectores, oraciones = chunking_semantico(limpio, tolerancia=tolerancia)
        chunks = [o.strip() for o in oraciones if o and o.strip()]
        return chunks or [limpio]

    if estrategia == "sentence-aware":
        unidades = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", limpio) if s.strip()]
    elif estrategia == "fixed-size":
        unidades = limpio.split()
    else:
        raise ValueError("estrategia debe ser 'fixed-size', 'sentence-aware' o 'semantic'.")

    chunks: list[str] = []
    actual = ""
    for unidad in unidades:
        if not actual:
            actual = unidad
        elif len(actual) + 1 + len(unidad) <= max_caracteres:
            actual = f"{actual} {unidad}"
        else:
            chunks.append(actual)
            actual = unidad
    if actual:
        chunks.append(actual)
    return chunks or [limpio]


def _generar_vector_texto_384(texto: str, modelo: str = "all-MiniLM-L6-v2") -> list[float]:
    """Genera un embedding de 384 dimensiones según el modelo indicado."""
    if "minilm" in modelo.lower():
        return crear_vector_minilm(texto)
    return crear_vector_de_oracion(texto, dimensionalidad=384)


def insertar_protocolo_con_embeddings(
    nombre: str,
    texto: str,
    version: str = "1.0",
    idioma: str = "es",
    fuente: str = "Laboratorio Interno",
    estrategia_chunking: str = "sentence-aware",
    modelo_embedding: str = "all-MiniLM-L6-v2",
    max_caracteres: int = 450,
) -> dict[str, Any]:
    """Inserta un protocolo en protocolo_estandar y sus fragmentos vectorizados en embeddings_texto."""
    if idioma not in ("es", "en"):
        raise ValueError("El idioma debe ser 'es' o 'en'.")

    chunks = _dividir_texto_en_chunks(
        texto, estrategia=estrategia_chunking, max_caracteres=max_caracteres
    )
    vectores = [_generar_vector_texto_384(chunk, modelo=modelo_embedding) for chunk in chunks]

    with _DB_LOCK:
        _asegurar_conexion()
        try:
            cur.execute(
                """
                INSERT INTO protocolo_estandar (nombre, version, idioma, fuente, texto)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id_protocolo;
                """,
                (nombre, version, idioma, fuente, texto),
            )
            id_protocolo = cur.fetchone()[0]

            for idx, (chunk, vector) in enumerate(zip(chunks, vectores)):
                cur.execute(
                    """
                    INSERT INTO embeddings_texto
                        (id_protocolo, chunk_id, estrategia_chunking, chunk_texto, vector_embedding, modelo)
                    VALUES (%s, %s, %s, %s, %s::vector, %s);
                    """,
                    (id_protocolo, idx, estrategia_chunking, chunk, str(vector), modelo_embedding),
                )

            conn.commit()
            return {
                "id_protocolo": id_protocolo,
                "total_chunks": len(chunks),
                "estrategia_chunking": estrategia_chunking,
                "modelo": modelo_embedding,
            }
        except Exception:
            conn.rollback()
            raise


def insertar_imagen_con_embedding(
    id_protocolo: int,
    ruta_archivo: str,
    descripcion: str,
    id_muestra: int | None = None,
    imagen: bytes | bytearray | memoryview | str | os.PathLike[str] | None = None,
    modelo_embedding: str = "clip-vit-base-patch32",
) -> dict[str, Any]:
    """Registra una imagen en imagenes y su embedding CLIP (512 dims) en embeddings_imagen."""
    fuente_img = imagen if imagen is not None else ruta_archivo
    vector_clip = crear_vector_clip_imagen(fuente_img)

    with _DB_LOCK:
        _asegurar_conexion()
        try:
            cur.execute(
                """
                INSERT INTO imagenes (id_protocolo, id_muestra, ruta_archivo, descripcion)
                VALUES (%s, %s, %s, %s)
                RETURNING id_img;
                """,
                (id_protocolo, id_muestra, ruta_archivo, descripcion),
            )
            id_img = cur.fetchone()[0]

            cur.execute(
                """
                INSERT INTO embeddings_imagen (id_img, vector_embedding, modelo)
                VALUES (%s, %s::vector, %s)
                RETURNING id_embedding;
                """,
                (id_img, str(vector_clip), modelo_embedding),
            )
            id_embedding = cur.fetchone()[0]
            conn.commit()
            return {
                "id_img": id_img,
                "id_embedding": id_embedding,
                "ruta_archivo": ruta_archivo,
                "modelo": modelo_embedding,
            }
        except Exception:
            conn.rollback()
            raise


def registrar_consulta_rag(
    id_investigador: int,
    texto_pregunta: str,
    modelo_texto: str = "all-MiniLM-L6-v2",
    incluir_clip_texto: bool = True,
    resultados_encontrados: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Registra una consulta en consultas, sus vectores en query_embeddings y los resultados encontrados."""
    vector_texto = _generar_vector_texto_384(texto_pregunta, modelo=modelo_texto)
    vector_clip = crear_vector_clip_texto(texto_pregunta) if incluir_clip_texto else None

    with _DB_LOCK:
        _asegurar_conexion()
        try:
            cur.execute(
                """
                INSERT INTO consultas (id_investigador, texto_pregunta)
                VALUES (%s, %s)
                RETURNING id_consulta;
                """,
                (id_investigador, texto_pregunta),
            )
            id_consulta = cur.fetchone()[0]

            cur.execute(
                """
                INSERT INTO query_embeddings (id_consulta, vector_texto, vector_clip_texto, modelo)
                VALUES (%s, %s::vector, %s::vector, %s)
                RETURNING id_query_embedding;
                """,
                (
                    id_consulta,
                    str(vector_texto),
                    str(vector_clip) if vector_clip is not None else None,
                    modelo_texto,
                ),
            )
            id_query_embedding = cur.fetchone()[0]

            total_resultados = 0
            for item in resultados_encontrados or []:
                cur.execute(
                    """
                    INSERT INTO resultados (id_consulta, id_protocolo, id_img, score_similitud)
                    VALUES (%s, %s, %s, %s);
                    """,
                    (
                        id_consulta,
                        item.get("id_protocolo"),
                        item.get("id_img"),
                        item["score_similitud"],
                    ),
                )
                total_resultados += 1

            conn.commit()
            return {
                "id_consulta": id_consulta,
                "id_query_embedding": id_query_embedding,
                "total_resultados": total_resultados,
            }
        except Exception:
            conn.rollback()
            raise


_IMAGEN_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
_COLS_RUTA_PRIORIDAD = ("ruta_archivo", "ruta_imagen", "url_imagen", "ruta", "imagen", "archivo")
_COLS_DESC_PRIORIDAD = ("descripcion", "titulo", "nombre_producto", "nombre", "texto")


def _buscar_columna_prioritaria(cols_lower: list[str], prioridad: tuple[str, ...]) -> int | None:
    for candidata in prioridad:
        if candidata in cols_lower:
            return cols_lower.index(candidata)
    return None


def _construir_url_imagen(ruta_texto: str) -> str | None:
    """Convierte una ruta local o URL de imagen en una URL servible por FastAPI."""
    limpia = ruta_texto.strip().replace("\\", "/")
    if not limpia:
        return None
    if limpia.startswith(("http://", "https://", "/")):
        return limpia
    p = Path(limpia)
    if p.suffix.lower() not in _IMAGEN_EXTS and not p.is_file():
        return None
    if limpia.startswith("data/"):
        return f"/{limpia}"
    return f"/imagenes/archivo?ruta={quote(limpia)}"


def _extraer_imagenes_de_resultado(resultado: dict[str, Any]) -> list[dict[str, str | None]]:
    """Extrae rutas y descripciones de imágenes encontradas en filas devueltas por SQL."""
    columnas = [str(c) for c in (resultado.get("columnas") or [])]
    filas = resultado.get("filas") or []
    if not columnas or not filas:
        return []

    cols_lower = [c.lower() for c in columnas]
    idx_ruta = _buscar_columna_prioritaria(cols_lower, _COLS_RUTA_PRIORIDAD)
    idx_desc = _buscar_columna_prioritaria(cols_lower, _COLS_DESC_PRIORIDAD)

    encontradas: list[dict[str, str | None]] = []
    vistas: set[str] = set()
    for fila in filas:
        ruta_val: str | None = None
        if idx_ruta is not None and isinstance(fila[idx_ruta], str):
            ruta_val = fila[idx_ruta]
        else:
            for celda in fila:
                if isinstance(celda, str) and Path(celda.strip()).suffix.lower() in _IMAGEN_EXTS:
                    ruta_val = celda
                    break

        if not ruta_val:
            continue
        url = _construir_url_imagen(ruta_val)
        if not url:
            continue
        ruta_norm = ruta_val.strip().replace("\\", "/")
        if ruta_norm in vistas:
            continue
        vistas.add(ruta_norm)

        desc_val = None
        if idx_desc is not None and fila[idx_desc] is not None:
            desc_val = str(fila[idx_desc])
        encontradas.append({"ruta": ruta_norm, "url": url, "descripcion": desc_val})

    return encontradas


_MODELOS_RESPALDO_DEFECTO = (
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)
_CODIGOS_RESPALDO_GEMINI = {404, 429, 500, 503, 504}


def _generar_contenido_con_respaldo(
    modelo_preferido: str,
    contents: list[Any],
    config: types.GenerateContentConfig,
) -> tuple[Any, str]:
    """Llama a Gemini con respaldo automático de modelos ante saturación (503/504) o límite (429)."""
    candidatos = [modelo_preferido] + [
        m for m in _MODELOS_RESPALDO_DEFECTO if m != modelo_preferido
    ]
    ultimo_error: APIError | None = None

    for candidato in candidatos:
        try:
            resp = client.models.generate_content(
                model=candidato,
                contents=contents,
                config=config,
            )
            return resp, candidato
        except APIError as exc:
            ultimo_error = exc
            codigo = getattr(exc, "code", None)
            if codigo not in _CODIGOS_RESPALDO_GEMINI:
                raise

    if ultimo_error is not None:
        raise ultimo_error
    raise RuntimeError("No hay modelos Gemini configurados.")


def buscar_por_mensaje_detallado(
    contexto: str = "",
    ruta_imagen: str | os.PathLike[str] | None = None,
    imagen: bytes | bytearray | memoryview | str | os.PathLike[str] | None = None,
    modelo: str | None = None,
    max_pasos: int = 8,
    id_investigador: int | None = None,
    registrar_consulta: bool = False,
) -> dict[str, Any]:
    """Ejecuta consulta/creación multimodal y retorna texto de respuesta junto con las imágenes encontradas."""
    imagen_fuente = imagen if imagen is not None else ruta_imagen
    texto_usuario = (contexto or "").strip()

    if not texto_usuario and imagen_fuente is None:
        return {
            "respuesta": "Por favor escribe una pregunta, instrucción de creación o envía una imagen.",
            "imagenes": [],
        }

    img_bytes: bytes | None = None
    img_mime: str | None = None
    if imagen_fuente is not None:
        img_bytes, img_mime = leer_imagen_bytes_y_mime(imagen_fuente)
        if not texto_usuario:
            texto_usuario = (
                "Analiza la imagen adjunta y busca en la base de datos registros relacionados "
                "o imágenes similares."
            )

    if registrar_consulta and id_investigador is not None:
        try:
            registrar_consulta_rag(id_investigador=id_investigador, texto_pregunta=texto_usuario)
        except psycopg2.Error:
            conn.rollback()

    modelo_usar = modelo or os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
    esquema_bd = _obtener_esquema_bd()
    cache_vectores: dict[tuple[str, str, int], list[float]] = {}
    ultimas_imagenes: list[dict[str, str | None]] = []

    system_instruction = (
        "Eres un asistente experto multimodal sobre bases de datos PostgreSQL (SQL de consulta y creación + RAG de texto + MiniLM + CLIP). "
        "Responde siempre en español, de forma natural y adaptada al mensaje del usuario.\n\n"
        "Reglas estrictas:\n"
        "1. Usa ÚNICAMENTE el esquema descubierto, el contenido visual de la imagen adjunta (si existe) y los resultados reales de "
        "ejecutar_sql y crear_en_bd. Nunca inventes filas, IDs, columnas ni confirmes creaciones que no hayan devuelto éxito.\n"
        "2. Lectura vs Creación:\n"
        "   - Si el usuario solo pregunta o busca información: usa únicamente ejecutar_sql (nunca modifiques la BD sin petición explícita).\n"
        "   - Si el usuario pide CREAR, REGISTRAR, GUARDAR o INSERTAR registros o tablas: primero verifica con ejecutar_sql si existen "
        "las referencias FK necesarias (por ejemplo, id_departamento, id_investigador, id_protocolo) y luego usa crear_en_bd con "
        "INSERT INTO ... RETURNING * (o CREATE TABLE / CREATE INDEX). Si faltan datos obligatorios NOT NULL sin default ni indicación "
        "del usuario, no inventes correos ni llaves foráneas inexistentes: indícale claramente al usuario qué dato falta.\n"
        "3. Estrategia vectorial según el esquema (tanto al consultar con ejecutar_sql como al insertar con crear_en_bd):\n"
        "   - Columnas marcadas con [MINILM] o modelo=all-MiniLM-L6-v2 (384 dims): usa {{EMBEDDING_MINILM:texto}}::vector.\n"
        "   - Columnas marcadas con [CLIP] o modelo=clip-vit-base-patch32 (512 dims):\n"
        "     * Desde texto (consulta o descripción visual): usa {{EMBEDDING_CLIP:descripción visual concisa}}::vector.\n"
        "     * Desde la imagen adjunta (búsqueda visual o guardado en embeddings_imagen): usa {{EMBEDDING_IMAGEN}}::vector.\n"
        "     * Al consultar imágenes, incluye siempre ruta_archivo y descripcion en el SELECT y ajusta LIMIT (1 a 3 si busca una imagen específica, más si pide listarlas).\n"
        "   - Otras columnas [VECTOR dim=N] (p. ej. 768 dims o modelo=gemini-embedding-001): usa {{EMBEDDING:texto|N}}::vector.\n"
        "4. Para consultas globales o estructuradas (conteos, listados completos, mínimos/máximos, filtros exactos), usa SQL directo sin "
        "limitar artificialmente con búsqueda vectorial. Si una tabla de embeddings está [vacía] o sin coincidencias útiles, respalda con SELECT / ILIKE.\n"
        "5. Nunca selecciones columnas de tipo vector en SELECT; úsalas solo en ORDER BY/distancias o en INSERT.\n"
        "6. Si una sentencia SQL falla (por constraint CHECK, NOT NULL, UNIQUE o sintaxis), corrígela según el esquema y reintenta.\n"
        "7. No muestres SQL ni detalles técnicos internos salvo que el usuario lo pida explícitamente."
    )

    nota_imagen = (
        "Imagen adjunta: sí (disponible para análisis visual y para {{EMBEDDING_IMAGEN}}::vector)."
        if img_bytes is not None
        else "Imagen adjunta: no."
    )
    partes_usuario: list[Any] = [
        types.Part.from_text(
            text=(
                f"Esquema actual de la base de datos:\n{esquema_bd}\n\n"
                f"{nota_imagen}\n"
                f"Mensaje del usuario:\n{texto_usuario}"
            )
        )
    ]
    if img_bytes is not None and img_mime is not None:
        partes_usuario.append(types.Part.from_bytes(data=img_bytes, mime_type=img_mime))

    contents: list[Any] = [types.Content(role="user", parts=partes_usuario)]

    config_con_tools = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[_HERRAMIENTA_SQL],
        temperature=0.0,
    )

    modelo_activo = modelo_usar
    for _ in range(max_pasos):
        response, modelo_activo = _generar_contenido_con_respaldo(
            modelo_activo,
            contents=contents,
            config=config_con_tools,
        )

        function_calls = response.function_calls or []
        if not function_calls:
            texto = (response.text or "").strip()
            return {
                "respuesta": texto or "No fue posible generar una respuesta con la información disponible.",
                "imagenes": ultimas_imagenes[:6],
            }

        candidate_content = (
            response.candidates[0].content
            if response.candidates and response.candidates[0].content is not None
            else types.Content(
                role="model",
                parts=[types.Part(function_call=fc) for fc in function_calls],
            )
        )
        contents.append(candidate_content)

        partes_respuesta = []
        for fc in function_calls:
            sql_arg = (fc.args or {}).get("sql", "")
            if fc.name == "ejecutar_sql":
                resultado = _ejecutar_sql_lectura(
                    sql_arg, cache_vectores, imagen_bytes=img_bytes
                )
            elif fc.name == "crear_en_bd":
                resultado = _ejecutar_sql_creacion(
                    sql_arg, cache_vectores, imagen_bytes=img_bytes
                )
            else:
                resultado = {"error": f"Herramienta no soportada: {fc.name}"}

            imgs_encontradas = _extraer_imagenes_de_resultado(resultado)
            if imgs_encontradas:
                ultimas_imagenes = imgs_encontradas

            partes_respuesta.append(
                types.Part.from_function_response(
                    name=fc.name,
                    response=resultado,
                )
            )

        contents.append(types.Content(role="user", parts=partes_respuesta))

    contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text="Con los datos obtenidos hasta ahora, redacta la respuesta final para el usuario sin inventar información."
                )
            ],
        )
    )
    respuesta_final, _ = _generar_contenido_con_respaldo(
        modelo_activo,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
        ),
    )
    texto_final = (respuesta_final.text or "").strip()
    return {
        "respuesta": texto_final or "No fue posible generar una respuesta con la información disponible.",
        "imagenes": ultimas_imagenes[:6],
    }


def buscar_por_mensaje(
    contexto: str = "",
    ruta_imagen: str | os.PathLike[str] | None = None,
    imagen: bytes | bytearray | memoryview | str | os.PathLike[str] | None = None,
    modelo: str | None = None,
    max_pasos: int = 8,
    id_investigador: int | None = None,
    registrar_consulta: bool = False,
) -> str:
    """Responde consultas o crea registros/tablas (texto y/o imagen) sobre cualquier esquema PostgreSQL."""
    return buscar_por_mensaje_detallado(
        contexto=contexto,
        ruta_imagen=ruta_imagen,
        imagen=imagen,
        modelo=modelo,
        max_pasos=max_pasos,
        id_investigador=id_investigador,
        registrar_consulta=registrar_consulta,
    )["respuesta"]
