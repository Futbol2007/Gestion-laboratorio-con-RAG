import base64
import datetime
import decimal
import io
import math
import os
import socket
import tempfile
import threading
import time
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import uvicorn
from fastapi.testclient import TestClient
from google.genai.errors import APIError
from PIL import Image

import Functions.Conexion_Bases_De_Datos as db
from Functions.Chunking import chunking_semantico
from Functions.Embedding import (
    crear_vector_clip_imagen,
    crear_vector_clip_texto,
    crear_vector_de_oracion,
    crear_vector_minilm,
    leer_imagen_bytes_y_mime,
)
from Functions.OperacionesVectoriales import distancia_cosenoidal
from api import app


def _imagen_bytes(color=(220, 20, 20), fmt="PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format=fmt)
    return buf.getvalue()


class TestOperacionesYChunking(unittest.TestCase):
    def test_distancia_cosenoidal(self):
        self.assertAlmostEqual(distancia_cosenoidal([1.0, 0.0], [1.0, 0.0]), 0.0, places=6)
        self.assertAlmostEqual(distancia_cosenoidal([1.0, 0.0], [0.0, 1.0]), 1.0, places=6)
        self.assertAlmostEqual(distancia_cosenoidal([1.0, 0.0], [-1.0, 0.0]), 2.0, places=6)
        with self.assertRaises(Exception):
            distancia_cosenoidal([1.0, 0.0], [1.0])

    def test_chunking_semantico_y_dividir_chunks(self):
        texto = (
            "El protocolo inicia con la preparación en hielo. "
            "- Luego se ajusta el termociclador a 95 grados. "
            "Finalmente se verifica la muestra en gel."
        )
        fake_vec = lambda t: [1.0, 0.0] if "hielo" in t else [0.95, 0.05]
        with patch("Functions.Chunking.crear_vector_de_oracion", side_effect=fake_vec):
            vectores, oraciones = chunking_semantico(texto, tolerancia=0.55)
        self.assertGreaterEqual(len(vectores), 2)
        self.assertEqual(len(vectores), len(oraciones))
        self.assertFalse(any(o.startswith("-") for o in oraciones))

        sent = db._dividir_texto_en_chunks(texto, estrategia="sentence-aware", max_caracteres=60)
        fixed = db._dividir_texto_en_chunks(texto, estrategia="fixed-size", max_caracteres=55)
        self.assertGreaterEqual(len(sent), 2)
        self.assertGreaterEqual(len(fixed), 2)
        with patch("Functions.Chunking.crear_vector_de_oracion", side_effect=fake_vec):
            sem = db._dividir_texto_en_chunks(texto, estrategia="semantic")
        self.assertGreaterEqual(len(sem), 1)
        with self.assertRaises(ValueError):
            db._dividir_texto_en_chunks("   ")
        with self.assertRaises(ValueError):
            db._dividir_texto_en_chunks(texto, estrategia="no-existe")


class TestEmbeddingsYImagenes(unittest.TestCase):
    def test_leer_imagen_bytes_y_mime_varios_formatos(self):
        for fmt, mime_esp in (("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")):
            raw = _imagen_bytes(fmt=fmt)
            leidos, mime = leer_imagen_bytes_y_mime(raw)
            self.assertEqual(leidos, raw)
            self.assertEqual(mime, mime_esp)

        with self.assertRaises(FileNotFoundError):
            leer_imagen_bytes_y_mime("archivo_inexistente_xyz_999.png")
        with self.assertRaises(TypeError):
            leer_imagen_bytes_y_mime(12345)  # type: ignore[arg-type]

    def test_vectores_reales_minilm_y_clip(self):
        v1 = crear_vector_minilm("protocolo de centrifugación de muestras sanguíneas")
        v2 = crear_vector_minilm("centrifugado de sangre en laboratorio")
        v3 = crear_vector_minilm("receta tradicional de pastel de chocolate")
        self.assertEqual(len(v1), 384)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in v1)), 1.0, places=4)
        self.assertGreater(
            sum(a * b for a, b in zip(v1, v2)),
            sum(a * b for a, b in zip(v1, v3)),
        )

        red = _imagen_bytes((220, 20, 20), fmt="PNG")
        v_clip_img = crear_vector_clip_imagen(red)
        v_clip_red = crear_vector_clip_texto("a red square")
        v_clip_blue = crear_vector_clip_texto("a blue ocean")
        self.assertEqual(len(v_clip_img), 512)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in v_clip_img)), 1.0, places=4)
        self.assertGreater(
            sum(a * b for a, b in zip(v_clip_img, v_clip_red)),
            sum(a * b for a, b in zip(v_clip_img, v_clip_blue)),
        )

    def test_gemini_embedding_live_384_y_768(self):
        v384 = crear_vector_de_oracion("protocolo PCR", dimensionalidad=384)
        v768 = crear_vector_de_oracion("protocolo PCR", dimensionalidad=768)
        self.assertEqual(len(v384), 384)
        self.assertEqual(len(v768), 768)


class TestValidacionSqlYSerializacion(unittest.TestCase):
    def test_validar_sql_solo_lectura(self):
        self.assertEqual(
            db._validar_sql_solo_lectura("```sql\nSELECT * FROM producto;\n```"),
            "SELECT * FROM producto",
        )
        for q in (
            "/* info */ WITH c AS (SELECT 1 FROM t WHERE x = 'DELETE') SELECT * FROM c",
            "SELECT p.nombre FROM embeddings_texto et ORDER BY et.vector_embedding <=> {{EMBEDDING_MINILM:adn}}::vector LIMIT 5",
            "SELECT i.ruta_archivo FROM embeddings_imagen ei ORDER BY ei.vector_embedding <=> {{EMBEDDING_CLIP:microscope}}::vector LIMIT 5",
            "SELECT i.ruta_archivo FROM embeddings_imagen ei ORDER BY ei.vector_embedding <=> {{EMBEDDING_IMAGEN}}::vector LIMIT 5",
        ):
            self.assertEqual(db._validar_sql_solo_lectura(q), q)

        for bloqueada in (
            "",
            "INSERT INTO departamento (nombre) VALUES ('X')",
            "UPDATE departamento SET nombre = 'Y'",
            "DELETE FROM departamento",
            "DROP TABLE departamento",
            "WITH d AS (DELETE FROM departamento RETURNING *) SELECT * FROM d",
            "SELECT 1; DROP TABLE departamento",
            "SELECT $$DROP TABLE x$$",
        ):
            with self.subTest(bloqueada=bloqueada):
                with self.assertRaises(ValueError):
                    db._validar_sql_solo_lectura(bloqueada)

    def test_validar_sql_creacion(self):
        validas = [
            "INSERT INTO public.departamento (nombre) VALUES ('Biología') RETURNING *;",
            "WITH d AS (SELECT id_departamento FROM public.departamento LIMIT 1) INSERT INTO public.investigador (nombre, email, id_departamento) SELECT 'Ana', 'ana@x.co', id_departamento FROM d RETURNING *;",
            "CREATE TABLE IF NOT EXISTS public.tmp_tabla (id SERIAL PRIMARY KEY, id_ref INT REFERENCES departamento(id_departamento) ON DELETE CASCADE);",
            "CREATE INDEX IF NOT EXISTS idx_tmp ON public.departamento (nombre);",
            "CREATE SCHEMA IF NOT EXISTS pruebas;",
        ]
        for q in validas:
            with self.subTest(valida=q):
                self.assertTrue(db._validar_sql_creacion(q))

        bloqueadas = [
            "SELECT * FROM public.departamento",
            "UPDATE public.departamento SET nombre = 'X'",
            "DELETE FROM public.departamento",
            "DROP TABLE public.departamento",
            "ALTER TABLE public.departamento ADD COLUMN x TEXT",
            "TRUNCATE TABLE public.departamento",
            "CREATE OR REPLACE FUNCTION evil() RETURNS void AS 'SELECT 1' LANGUAGE SQL",
            "CREATE TABLE t (x INT); DROP TABLE departamento",
            "WITH d AS (DELETE FROM departamento RETURNING *) INSERT INTO otra SELECT * FROM d",
        ]
        for q in bloqueadas:
            with self.subTest(bloqueada=q):
                with self.assertRaises(ValueError):
                    db._validar_sql_creacion(q)

    def test_expandir_embeddings_en_sql_y_cache(self):
        llamadas = []

        def fake_text(texto, dimensionalidad=768):
            llamadas.append(("TEXT", texto, dimensionalidad))
            return [0.25] * dimensionalidad

        def fake_minilm(texto):
            llamadas.append(("MINILM", texto, 384))
            return [0.33] * 384

        def fake_clip_txt(texto):
            llamadas.append(("CLIP_TXT", texto, 512))
            return [0.5] * 512

        def fake_clip_img(img_bytes):
            llamadas.append(("CLIP_IMG", len(img_bytes), 512))
            return [0.75] * 512

        cache = {}
        img_raw = _imagen_bytes()
        with (
            patch.object(db, "crear_vector_de_oracion", side_effect=fake_text),
            patch.object(db, "crear_vector_minilm", side_effect=fake_minilm),
            patch.object(db, "crear_vector_clip_texto", side_effect=fake_clip_txt),
            patch.object(db, "crear_vector_clip_imagen", side_effect=fake_clip_img),
        ):
            sql = (
                "SELECT nombre FROM protocolo_estandar WHERE texto ILIKE '%pcr%' "
                "ORDER BY v1 <=> {{EMBEDDING:consulta|768}}::vector, "
                "v2 <=> {{EMBEDDING_MINILM:extraccion adn}}::vector, "
                "v2 <=> {{EMBEDDING_MINILM:extraccion adn|384}}::vector, "
                "v3 <=> {{EMBEDDING_CLIP:microscope cell}}::vector, "
                "v3 <=> {{EMBEDDING_IMAGEN}}::vector LIMIT 5"
            )
            sql_final, params = db._expandir_embeddings_en_sql(sql, cache, imagen_bytes=img_raw)

        self.assertIn("ILIKE '%%pcr%%'", sql_final)
        self.assertEqual(sql_final.count("%s"), 5)
        self.assertEqual(len(eval(params[0])), 768)
        self.assertEqual(len(eval(params[1])), 384)
        self.assertEqual(len(eval(params[3])), 512)
        self.assertEqual(len(eval(params[4])), 512)
        self.assertEqual(len(llamadas), 4)

        with self.assertRaises(ValueError):
            db._expandir_embeddings_en_sql(
                "SELECT * FROM t ORDER BY v <=> {{EMBEDDING_IMAGEN}}::vector",
                {},
                imagen_bytes=None,
            )

    def test_serializar_valor_y_bucle_reintento_buscar_por_mensaje(self):
        self.assertEqual(db._serializar_valor(decimal.Decimal("12.34")), 12.34)
        self.assertEqual(db._serializar_valor(datetime.date(2026, 12, 6)), "2026-12-06")
        u = uuid.uuid4()
        self.assertEqual(db._serializar_valor(u), str(u))
        self.assertEqual(db._serializar_valor(b"abc"), "<binario 3 bytes>")
        self.assertEqual(db._serializar_valor([0.1] * 384), "<vector(384) omitido>")
        self.assertTrue(db._serializar_valor("a" * 2500).endswith("... [truncado]"))

        step = {"n": 0}

        def fake_gen(model, contents, config):
            idx = step["n"]
            step["n"] += 1
            if idx == 0:
                fc = SimpleNamespace(name="ejecutar_sql", args={"sql": "SELECT no_existe FROM public.departamento;"})
                return SimpleNamespace(
                    function_calls=[fc],
                    text=None,
                    candidates=[SimpleNamespace(content=db.types.Content(role="model", parts=[db.types.Part(function_call=fc)]))],
                )
            if idx == 1:
                fc = SimpleNamespace(name="ejecutar_sql", args={"sql": "SELECT count(*) FROM public.departamento;"})
                return SimpleNamespace(
                    function_calls=[fc],
                    text=None,
                    candidates=[SimpleNamespace(content=db.types.Content(role="model", parts=[db.types.Part(function_call=fc)]))],
                )
            return SimpleNamespace(function_calls=[], text="Conteo verificado tras reintento.", candidates=[])

        with patch.object(db.client.models, "generate_content", side_effect=fake_gen):
            self.assertEqual(db.buscar_por_mensaje("¿Cuántos deptos hay?"), "Conteo verificado tras reintento.")

        # Verifica respaldo automático de modelo ante error 503 UNAVAILABLE
        modelos_probados = []

        def fake_503_fallback(model, contents, config):
            modelos_probados.append(model)
            if model == "gemini-3.5-flash":
                raise APIError(503, {"error": {"code": 503, "message": "High demand"}})
            return SimpleNamespace(function_calls=[], text=f"Respondido por {model}", candidates=[])

        with patch.object(db.client.models, "generate_content", side_effect=fake_503_fallback):
            out_fb = db.buscar_por_mensaje("hola")
        self.assertEqual(modelos_probados, ["gemini-3.5-flash", "gemini-3-flash-preview"])
        self.assertEqual(out_fb, "Respondido por gemini-3-flash-preview")


class TestApiEndpointsValidacionYHttpReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_ui_estaticos_y_cors(self):
        resp_root = self.client.get("/")
        self.assertEqual(resp_root.status_code, 200)
        self.assertIn("Laboratorio RAG Multimodal", resp_root.text)

        resp = self.client.get("/health", headers={"Origin": "http://localhost:5173"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})
        self.assertEqual(resp.headers.get("access-control-allow-origin"), "*")

        resp_img_static = self.client.get("/data/imagenes_lab/electroforesis_uv.jpg")
        self.assertEqual(resp_img_static.status_code, 200)
        self.assertIn("image/jpeg", resp_img_static.headers.get("content-type", ""))

        resp_img_safe = self.client.get("/imagenes/archivo", params={"ruta": "data/imagenes_lab/electroforesis_uv.jpg"})
        self.assertEqual(resp_img_safe.status_code, 200)

        self.assertEqual(self.client.get("/imagenes/archivo", params={"ruta": ".env"}).status_code, 400)
        self.assertEqual(self.client.get("/imagenes/archivo", params={"ruta": "../../etc/passwd"}).status_code, 403)
        self.assertEqual(self.client.get("/imagenes/archivo", params={"ruta": "/etc/passwd"}).status_code, 403)

    def test_preguntar_validaciones_y_api_error_429(self):
        self.assertEqual(self.client.post("/preguntar", json={"pregunta": ""}).status_code, 422)
        self.assertEqual(self.client.post("/preguntar", json={"pregunta": "   "}).status_code, 400)
        self.assertEqual(
            self.client.post("/preguntar", json={"pregunta": "hola", "imagen_base64": "no-es-base64!!!"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/preguntar", json={"pregunta": "hola", "ruta_imagen": "no_existe_123.png"}).status_code,
            400,
        )
        with patch("api.buscar_por_mensaje_detallado", side_effect=APIError(429, {"error": {"message": "Quota exceeded"}})):
            resp_429 = self.client.post("/preguntar", json={"pregunta": "hola"})
        self.assertEqual(resp_429.status_code, 429)

    def test_preguntar_base64_envia_bytes_y_devuelve_imagenes(self):
        red = _imagen_bytes((220, 20, 20))
        b64 = "data:image/png;base64," + base64.b64encode(red).decode("ascii")
        retorno = {
            "respuesta": "Respuesta simulada OK",
            "imagenes": [
                {
                    "ruta": "data/imagenes_lab/electroforesis_uv.jpg",
                    "url": "/data/imagenes_lab/electroforesis_uv.jpg",
                    "descripcion": "Gel UV",
                }
            ],
        }
        with patch("api.buscar_por_mensaje_detallado", return_value=retorno) as mock_buscar:
            resp = self.client.post(
                "/preguntar",
                json={"pregunta": "¿Qué ves en la imagen?", "imagen_base64": b64},
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.json(),
            {
                "pregunta": "¿Qué ves en la imagen?",
                "respuesta": "Respuesta simulada OK",
                "imagenes": retorno["imagenes"],
            },
        )
        mock_buscar.assert_called_once()
        self.assertEqual(mock_buscar.call_args.kwargs["imagen"], red)

    def test_preguntar_imagen_multipart_validaciones(self):
        resp_vacio = self.client.post(
            "/preguntar/imagen",
            data={"pregunta": "analiza"},
            files={"archivo": ("vacio.png", b"", "image/png")},
        )
        self.assertEqual(resp_vacio.status_code, 400)

        resp_corrupto = self.client.post(
            "/preguntar/imagen",
            data={"pregunta": "analiza"},
            files={"archivo": ("malo.png", b"no soy imagen", "image/png")},
        )
        self.assertEqual(resp_corrupto.status_code, 400)

    def test_servidor_uvicorn_http_real(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        try:
            for _ in range(50):
                if server.started:
                    break
                time.sleep(0.1)
            self.assertTrue(server.started, "El servidor Uvicorn no inició a tiempo.")

            base_url = f"http://127.0.0.1:{port}"
            r_health = httpx.get(f"{base_url}/health", timeout=5.0)
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json(), {"status": "ok"})

            with patch("api.buscar_por_mensaje_detallado", return_value={"respuesta": "Respuesta HTTP real OK", "imagenes": []}):
                r_post = httpx.post(
                    f"{base_url}/preguntar",
                    json={"pregunta": "¿Funciona el endpoint?"},
                    timeout=5.0,
                )
            self.assertEqual(r_post.status_code, 200)
            self.assertEqual(
                r_post.json(),
                {"pregunta": "¿Funciona el endpoint?", "respuesta": "Respuesta HTTP real OK", "imagenes": []},
            )
        finally:
            server.should_exit = True
            thread.join(timeout=5.0)


class TestIntegracionApiDbModelos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_esquema_y_create_table_dinamico_en_neondb(self):
        esquema = db._obtener_esquema_bd()
        self.assertIn("VECTOR dim=384 | MINILM | modelo=all-MiniLM-L6-v2", esquema)
        self.assertIn("VECTOR dim=512 | CLIP | modelo=clip-vit-base-patch32", esquema)
        self.assertIn("Reglas: CHECK", esquema)

        tabla_tmp = f"tmp_prueba_{uuid.uuid4().hex[:8]}"
        try:
            res_create = db._ejecutar_sql_creacion(
                f"CREATE TABLE public.{tabla_tmp} (id SERIAL PRIMARY KEY, etiqueta TEXT NOT NULL);",
                {},
            )
            self.assertTrue(res_create.get("ok"), res_create)
            self.assertIn(f"public.{tabla_tmp}", res_create.get("esquema_actualizado", ""))

            res_ins = db._ejecutar_sql_creacion(
                f"INSERT INTO public.{tabla_tmp} (etiqueta) VALUES ('valor_ok') RETURNING id, etiqueta;",
                {},
            )
            self.assertTrue(res_ins.get("ok"), res_ins)
            self.assertEqual(res_ins["filas"], [[1, "valor_ok"]])
        finally:
            with db._DB_LOCK:
                db._asegurar_conexion()
                db.cur.execute(f"DROP TABLE IF EXISTS public.{tabla_tmp};")
                db.conn.commit()

    def test_flujo_completo_bd_api_minilm_y_clip(self):
        red_bytes = _imagen_bytes((220, 20, 20))
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(red_bytes)
            tmp_path = tmp.name

        sufijo = uuid.uuid4().hex[:6]
        nombre_depto = f"Depto Prueba {sufijo}"
        nombre_inv = f"Dr. Prueba {sufijo}"
        email_inv = f"prueba_{sufijo}@ucaldas.edu.co"
        nombre_prot = f"Protocolo PCR {sufijo}"
        ids_cleanup: dict[str, int] = {}

        try:
            # 1. Crear departamento e investigador vía endpoint POST /preguntar (tool crear_en_bd real en Neon DB)
            def mock_crear_depto_e_inv(model, contents, config):
                if len(contents) == 1:
                    fc = SimpleNamespace(
                        name="crear_en_bd",
                        args={
                            "sql": (
                                f"INSERT INTO public.departamento (nombre) "
                                f"VALUES ('{nombre_depto}') RETURNING id_departamento, nombre;"
                            )
                        },
                    )
                    return SimpleNamespace(
                        function_calls=[fc],
                        text=None,
                        candidates=[SimpleNamespace(content=db.types.Content(role="model", parts=[db.types.Part(function_call=fc)]))],
                    )
                if len(contents) == 3:
                    id_dep = contents[-1].parts[0].function_response.response["filas"][0][0]
                    fc = SimpleNamespace(
                        name="crear_en_bd",
                        args={
                            "sql": (
                                f"INSERT INTO public.investigador (nombre, email, rol, id_departamento) "
                                f"VALUES ('{nombre_inv}', '{email_inv}', 'investigador', {id_dep}) "
                                "RETURNING id_investigador, nombre;"
                            )
                        },
                    )
                    return SimpleNamespace(
                        function_calls=[fc],
                        text=None,
                        candidates=[SimpleNamespace(content=db.types.Content(role="model", parts=[db.types.Part(function_call=fc)]))],
                    )
                id_inv = contents[-1].parts[0].function_response.response["filas"][0][0]
                return SimpleNamespace(
                    function_calls=[],
                    text=f"Creados departamento e investigador id={id_inv}.",
                    candidates=[],
                )

            with patch.object(db.client.models, "generate_content", side_effect=mock_crear_depto_e_inv):
                resp_crear = self.client.post(
                    "/preguntar",
                    json={"pregunta": f"Crea el departamento {nombre_depto} y al investigador {nombre_inv}"},
                )
            self.assertEqual(resp_crear.status_code, 200, resp_crear.text)
            self.assertIn("Creados departamento e investigador", resp_crear.json()["respuesta"])

            with db._DB_LOCK:
                db._asegurar_conexion()
                db.cur.execute("SELECT id_departamento FROM public.departamento WHERE nombre = %s;", (nombre_depto,))
                ids_cleanup["id_departamento"] = db.cur.fetchone()[0]
                db.cur.execute("SELECT id_investigador FROM public.investigador WHERE email = %s;", (email_inv,))
                ids_cleanup["id_investigador"] = db.cur.fetchone()[0]
                db.conn.rollback()

            # 2. Insertar protocolo con chunks all-MiniLM-L6-v2 e imagen con CLIP en Neon DB
            res_prot = db.insertar_protocolo_con_embeddings(
                nombre=nombre_prot,
                texto=(
                    "Preparar los reactivos de extracción en cámara fría a 4 grados. "
                    "Programar el termociclador exactamente a 95 grados para desnaturalización térmica."
                ),
                estrategia_chunking="sentence-aware",
                modelo_embedding="all-MiniLM-L6-v2",
                max_caracteres=80,
            )
            ids_cleanup["id_protocolo"] = res_prot["id_protocolo"]
            self.assertEqual(res_prot["total_chunks"], 2)

            res_img = db.insertar_imagen_con_embedding(
                id_protocolo=res_prot["id_protocolo"],
                ruta_archivo=tmp_path,
                descripcion="Patrón rojo de calibración óptica",
                modelo_embedding="clip-vit-base-patch32",
            )
            ids_cleanup["id_img"] = res_img["id_img"]

            # 3. Consultar protocolo vía POST /preguntar con búsqueda MiniLM real + registrar_consulta=True
            def mock_buscar_minilm(model, contents, config):
                if len(contents) == 1:
                    fc = SimpleNamespace(
                        name="ejecutar_sql",
                        args={
                            "sql": (
                                "SELECT p.nombre, et.chunk_texto "
                                "FROM public.embeddings_texto et "
                                "JOIN public.protocolo_estandar p ON p.id_protocolo = et.id_protocolo "
                                "ORDER BY et.vector_embedding <=> {{EMBEDDING_MINILM:termociclador 95 grados desnaturalización}}::vector "
                                "LIMIT 2;"
                            )
                        },
                    )
                    return SimpleNamespace(
                        function_calls=[fc],
                        text=None,
                        candidates=[SimpleNamespace(content=db.types.Content(role="model", parts=[db.types.Part(function_call=fc)]))],
                    )
                filas = contents[-1].parts[0].function_response.response["filas"]
                return SimpleNamespace(
                    function_calls=[],
                    text=f"El protocolo es {filas[0][0]}: {filas[0][1]}",
                    candidates=[],
                )

            with patch.object(db.client.models, "generate_content", side_effect=mock_buscar_minilm):
                resp_buscar = self.client.post(
                    "/preguntar",
                    json={
                        "pregunta": "¿Qué protocolo menciona 95 grados en el termociclador?",
                        "id_investigador": ids_cleanup["id_investigador"],
                        "registrar_consulta": True,
                    },
                )
            self.assertEqual(resp_buscar.status_code, 200, resp_buscar.text)
            self.assertIn(nombre_prot, resp_buscar.json()["respuesta"])
            self.assertIn("95 grados", resp_buscar.json()["respuesta"])

            with db._DB_LOCK:
                db._asegurar_conexion()
                db.cur.execute(
                    "SELECT c.id_consulta, qe.id_query_embedding "
                    "FROM public.consultas c "
                    "JOIN public.query_embeddings qe ON qe.id_consulta = c.id_consulta "
                    "WHERE c.id_investigador = %s;",
                    (ids_cleanup["id_investigador"],),
                )
                self.assertIsNotNone(db.cur.fetchone())
                db.conn.rollback()

            # 4. Consultar imagen vía multipart POST /preguntar/imagen con {{EMBEDDING_IMAGEN}} real en Neon DB
            def mock_buscar_clip_img(model, contents, config):
                if len(contents) == 1:
                    self.assertEqual(len(contents[0].parts), 2)
                    self.assertEqual(contents[0].parts[1].inline_data.mime_type, "image/png")
                    fc = SimpleNamespace(
                        name="ejecutar_sql",
                        args={
                            "sql": (
                                "SELECT p.nombre, i.ruta_archivo, i.descripcion "
                                "FROM public.embeddings_imagen ei "
                                "JOIN public.imagenes i ON i.id_img = ei.id_img "
                                "JOIN public.protocolo_estandar p ON p.id_protocolo = i.id_protocolo "
                                "ORDER BY ei.vector_embedding <=> {{EMBEDDING_IMAGEN}}::vector "
                                "LIMIT 1;"
                            )
                        },
                    )
                    return SimpleNamespace(
                        function_calls=[fc],
                        text=None,
                        candidates=[SimpleNamespace(content=db.types.Content(role="model", parts=[db.types.Part(function_call=fc)]))],
                    )
                filas = contents[-1].parts[0].function_response.response["filas"]
                return SimpleNamespace(
                    function_calls=[],
                    text=f"Coincide con '{filas[0][2]}' del protocolo {filas[0][0]}.",
                    candidates=[],
                )

            with patch.object(db.client.models, "generate_content", side_effect=mock_buscar_clip_img):
                resp_img = self.client.post(
                    "/preguntar/imagen",
                    data={"pregunta": "¿A qué protocolo pertenece esta imagen?"},
                    files={"archivo": ("rojo.png", red_bytes, "image/png")},
                )
            self.assertEqual(resp_img.status_code, 200, resp_img.text)
            data_img = resp_img.json()
            self.assertIn("Patrón rojo de calibración óptica", data_img["respuesta"])
            self.assertIn(nombre_prot, data_img["respuesta"])
            self.assertEqual(len(data_img["imagenes"]), 1)
            self.assertEqual(data_img["imagenes"][0]["descripcion"], "Patrón rojo de calibración óptica")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            with db._DB_LOCK:
                db._asegurar_conexion()
                if "id_investigador" in ids_cleanup:
                    db.cur.execute("DELETE FROM public.consultas WHERE id_investigador = %s;", (ids_cleanup["id_investigador"],))
                if "id_protocolo" in ids_cleanup:
                    db.cur.execute("DELETE FROM public.protocolo_estandar WHERE id_protocolo = %s;", (ids_cleanup["id_protocolo"],))
                if "id_investigador" in ids_cleanup:
                    db.cur.execute("DELETE FROM public.investigador WHERE id_investigador = %s;", (ids_cleanup["id_investigador"],))
                if "id_departamento" in ids_cleanup:
                    db.cur.execute("DELETE FROM public.departamento WHERE id_departamento = %s;", (ids_cleanup["id_departamento"],))
                db.conn.commit()

    @unittest.skipUnless(
        os.getenv("RUN_LIVE_GEMINI_TESTS") == "1",
        "Definir RUN_LIVE_GEMINI_TESTS=1 para ejecutar la prueba en vivo con cuota de Gemini.",
    )
    def test_endpoint_con_gemini_en_vivo(self):
        resp = self.client.post(
            "/preguntar",
            json={"pregunta": "¿Qué tablas existen para guardar protocolos e imágenes y tienen datos?"},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertIn("protocolo_estandar", resp.json()["respuesta"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
