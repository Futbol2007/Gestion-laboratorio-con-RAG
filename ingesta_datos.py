import argparse
from datetime import date, datetime, time

from Functions.Conexion_Bases_De_Datos import (
    _DB_LOCK,
    _asegurar_conexion,
    conn,
    cur,
    insertar_imagen_con_embedding,
    insertar_protocolo_con_embeddings,
    registrar_consulta_rag,
)


def _limpiar_tablas():
    """Vacía todas las tablas del esquema LIMS + RAG reiniciando secuencias."""
    tablas = [
        "evaluaciones",
        "resultados",
        "query_embeddings",
        "consultas",
        "embeddings_imagen",
        "embeddings_texto",
        "imagenes",
        "mantenimiento_equipo",
        "registro_uso_equipo",
        "equipo_laboratorio",
        "consumo_lote_reactivo",
        "lote_reactivo",
        "reactivo",
        "resultado_estructurado",
        "muestra",
        "desecho",
        "condicion_ambiental",
        "experimento",
        "protocolo_estandar",
        "proyecto_investigacion",
        "investigador",
        "departamento",
    ]
    with _DB_LOCK:
        _asegurar_conexion()
        cur.execute(
            f"TRUNCATE TABLE {', '.join(f'public.{t}' for t in tablas)} RESTART IDENTITY CASCADE;"
        )
        conn.commit()


def ejecutar_ingesta(reset: bool = False) -> dict[str, int]:
    """Carga un conjunto amplio de datos LIMS + chunks MiniLM + 14 imágenes CLIP en PostgreSQL."""
    with _DB_LOCK:
        _asegurar_conexion()
        cur.execute("SELECT count(*) FROM public.departamento;")
        existentes = cur.fetchone()[0]
        conn.rollback()

    if existentes > 0 and not reset:
        print(
            "La base de datos ya tiene registros. Ejecuta 'python ingesta_datos.py --reset' "
            "si deseas reiniciar e ingestar el catálogo ampliado."
        )
        return {}

    if reset:
        _limpiar_tablas()

    conteo: dict[str, int] = {}

    with _DB_LOCK:
        _asegurar_conexion()
        try:
            # 1. Departamentos (6)
            departamentos = [
                "Biología Molecular y Genética",
                "Microbiología Aplicada",
                "Química Analítica y Espectroscopía",
                "Bioquímica Clínica e Inmunología",
                "Farmacología y Toxicología",
                "Biotecnología Ambiental",
            ]
            ids_depto: dict[str, int] = {}
            for nombre in departamentos:
                cur.execute(
                    "INSERT INTO public.departamento (nombre) VALUES (%s) RETURNING id_departamento;",
                    (nombre,),
                )
                ids_depto[nombre] = cur.fetchone()[0]
            conteo["departamento"] = len(ids_depto)

            # 2. Investigadores (12)
            investigadores = [
                ("Dra. Laura Estupiñán", "laura.estupinan@ucaldas.edu.co", "admin", "Biología Molecular y Genética"),
                ("Dr. Mateo Noreña", "mateo.norena@ucaldas.edu.co", "investigador", "Biología Molecular y Genética"),
                ("Ing. Sofía Puerta", "sofia.puerta@ucaldas.edu.co", "analista", "Química Analítica y Espectroscopía"),
                ("Lic. Andrés Mejía", "andres.mejia@ucaldas.edu.co", "investigador", "Microbiología Aplicada"),
                ("Téc. Camila Vargas", "camila.vargas@ucaldas.edu.co", "tecnico", "Microbiología Aplicada"),
                ("Dra. Valentina Ospina", "valentina.ospina@ucaldas.edu.co", "investigador", "Bioquímica Clínica e Inmunología"),
                ("Dr. Santiago Giraldo", "santiago.giraldo@ucaldas.edu.co", "analista", "Farmacología y Toxicología"),
                ("MSc. Daniela Montoya", "daniela.montoya@ucaldas.edu.co", "investigador", "Biotecnología Ambiental"),
                ("Téc. Sebastián Rojas", "sebastian.rojas@ucaldas.edu.co", "tecnico", "Química Analítica y Espectroscopía"),
                ("Dr. Julián Castaño", "julian.castano@ucaldas.edu.co", "admin", "Bioquímica Clínica e Inmunología"),
                ("Bact. Natalia Quintero", "natalia.quintero@ucaldas.edu.co", "analista", "Microbiología Aplicada"),
                ("Ing. Felipe Arango", "felipe.arango@ucaldas.edu.co", "tecnico", "Biotecnología Ambiental"),
            ]
            ids_inv: dict[str, int] = {}
            for nombre, email, rol, depto in investigadores:
                cur.execute(
                    """
                    INSERT INTO public.investigador (nombre, email, rol, id_departamento)
                    VALUES (%s, %s, %s, %s) RETURNING id_investigador;
                    """,
                    (nombre, email, rol, ids_depto[depto]),
                )
                ids_inv[nombre] = cur.fetchone()[0]
            conteo["investigador"] = len(ids_inv)

            # 3. Proyectos de investigación (8)
            proyectos = [
                ("Caracterización genética de resistencia antimicrobiana en cepas clínicas", date(2026, 2, 10), "activo", ids_inv["Dra. Laura Estupiñán"]),
                ("Optimización de protocolos de microscopía de fluorescencia en cultivos celulares", date(2026, 4, 1), "activo", ids_inv["Dr. Mateo Noreña"]),
                ("Cuantificación espectrofotométrica de ácidos nucleicos en muestras ambientales", date(2025, 9, 15), "finalizado", ids_inv["Ing. Sofía Puerta"]),
                ("Vigilancia serológica mediante ensayos ELISA en muestras respiratorias", date(2026, 1, 20), "activo", ids_inv["Dra. Valentina Ospina"]),
                ("Perfil cromatográfico HPLC de metabolitos secundarios en extractos andinos", date(2026, 5, 12), "activo", ids_inv["Dr. Santiago Giraldo"]),
                ("Biorremediación de hidrocarburos por consorcios bacterianos nativos", date(2025, 11, 4), "pausado", ids_inv["MSc. Daniela Montoya"]),
                ("Estandarización de esterilización térmica y bioseguridad en cultivos BSL-2", date(2025, 6, 1), "finalizado", ids_inv["Lic. Andrés Mejía"]),
                ("Validación metrológica de pipeteo y pesaje analítico en trazas", date(2026, 7, 8), "activo", ids_inv["Dr. Julián Castaño"]),
            ]
            ids_proy: list[int] = []
            for titulo, f_ini, estado, id_ip in proyectos:
                cur.execute(
                    """
                    INSERT INTO public.proyecto_investigacion
                        (titulo, fecha_inicio, estado, id_investigador_principal)
                    VALUES (%s, %s, %s, %s) RETURNING id_proyecto_investigacion;
                    """,
                    (titulo, f_ini, estado, id_ip),
                )
                ids_proy.append(cur.fetchone()[0])
            conteo["proyecto_investigacion"] = len(ids_proy)
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    # 4. Protocolos estándar (12) + embeddings_texto (all-MiniLM-L6-v2, 384 dims)
    protocolos_data = [
        (
            "Amplificación de ADN por PCR en Termociclador",
            "1.0",
            "es",
            "Laboratorio de Genética UCaldas",
            (
                "Preparar la mezcla maestra de PCR en cámara fría sobre hielo utilizando buffer 1X, dNTPs, cloruro de magnesio, cebadores específicos y polimerasa Taq termoestable. "
                "Programar el termociclador con una desnaturalización inicial a 95 grados Celsius durante 3 minutos. "
                "Ejecutar 35 ciclos de amplificación con desnaturalización a 95 grados por 30 segundos, alineamiento a 58 grados por 30 segundos y extensión a 72 grados por 45 segundos, finalizando a 72 grados por 5 minutos."
            ),
        ),
        (
            "Electroforesis en Gel de Agarosa al 1.5% bajo Luz UV",
            "2.1",
            "es",
            "Manual de Biología Molecular",
            (
                "Disolver 1.5 gramos de agarosa grado biología molecular en 100 mililitros de buffer TAE 1X mediante calentamiento suave hasta lograr transparencia completa. "
                "Añadir el agente intercalante bajo campana de extracción y verter en la bandeja con peine hasta solidificar durante 25 minutos. "
                "Cargar las muestras de ADN junto con el marcador de peso molecular de 100 pb y correr a 100 voltios por 40 minutos. "
                "Colocar el gel en el transiluminador de luz ultravioleta para visualizar bandas nítidas de ADN amplificado."
            ),
        ),
        (
            "Cultivo Bacteriano y Aislamiento en Agar Nutritivo",
            "1.2",
            "es",
            "Laboratorio de Microbiología",
            (
                "Esterilizar el medio de cultivo en autoclave a 121 grados Celsius y 15 psi durante 15 minutos antes de servir en placas de Petri estériles. "
                "Realizar la siembra por agotamiento en estría usando asa bacteriológica previamente flameada. "
                "Incubar las placas invertidas a 37 grados Celsius durante 24 horas en estufa aeróbica y registrar morfología colonial y conteo UFC."
            ),
        ),
        (
            "Fluorescence Microscopy Staining of Endothelial Cells",
            "1.0",
            "en",
            "NIH Imaging Core",
            (
                "Fix bovine pulmonary artery endothelial cells with 4 percent paraformaldehyde for 15 minutes at room temperature and permeabilize with Triton X-100. "
                "Stain cell nuclei using blue fluorescent DAPI dye and label microtubules with green fluorescent Bodipy FL antibody conjugate. "
                "Label F-actin filaments using red fluorescent Texas Red phalloidin and acquire multi-channel fluorescence microscopy images."
            ),
        ),
        (
            "Centrifugación Diferencial y Cuantificación UV-Vis",
            "1.1",
            "es",
            "Laboratorio de Química Analítica",
            (
                "Balancear simétricamente los microtubos en el rotor de la centrífuga refrigerada a 12000 rpm durante 10 minutos a 4 grados Celsius para separar el sobrenadante plasmático. "
                "Transferir el sobrenadante limpio a una cubeta de cuarzo sin perturbar el sedimento celular. "
                "Medir absorbancia en el espectrofotómetro UV-Vis a 260 nm y 280 nm; una relación A260/A280 entre 1.8 y 2.0 indica alta pureza del ácido nucleico."
            ),
        ),
        (
            "Tinción Diferencial de Gram y Observación Microscópica",
            "1.4",
            "es",
            "Manual de Microbiología Clínica",
            (
                "Fijar el frotis bacteriano al calor suave sobre portaobjetos limpio y cubrir con cristal violeta durante 60 segundos antes de lavar con agua destilada. "
                "Aplicar solución mordiente de lugol por 1 minuto, decolorar brevemente con alcohol-acetona durante 15 segundos y teñir de contraste con safranina por 45 segundos. "
                "Observar al microscopio óptico con objetivo de inmersión 100X: las bacterias Gram positivas se observan violeta púrpura y las Gram negativas de color rojo rosado."
            ),
        ),
        (
            "Cuantificación Cromatográfica por HPLC en Fase Reversa",
            "2.0",
            "es",
            "Unidad de Química Analítica",
            (
                "Filtrar la fase móvil de acetonitrilo y agua grado HPLC por membrana de 0.22 micrómetros y desgasificar mediante ultrasonido durante 15 minutos. "
                "Estabilizar la columna C18 a flujo isocrático de 1.0 mL/min y temperatura de horno de 30 grados Celsius hasta obtener línea base estable en el detector UV. "
                "Inyectar 20 microlitros de muestra y estándares calibrados registrando tiempos de retención y áreas bajo la curva a 254 nm."
            ),
        ),
        (
            "Sandwich ELISA Protocol for Cytokine Quantification",
            "1.3",
            "en",
            "Immunology Assay Reference",
            (
                "Coat 96-well microtiter plates overnight at 4 degrees Celsius with capture antibody diluted in carbonate buffer and block non-specific sites with BSA for 1 hour. "
                "Add serum samples and serial standard dilutions into duplicate wells, incubate for 2 hours, and wash three times with PBS-Tween buffer. "
                "Incubate with HRP-conjugated detection antibody, add TMB chromogenic substrate for 15 minutes in the dark, stop with sulfuric acid, and read absorbance at 450 nm."
            ),
        ),
        (
            "Esterilización por Vapor Húmedo en Autoclave Vertical",
            "3.0",
            "es",
            "Comité de Bioseguridad UCaldas",
            (
                "Verificar el nivel de agua destilada en la cámara del autoclave y aflojar ligeramente las tapas de frascos de vidrio para evitar sobrepresión interna. "
                "Colocar cinta testigo química sobre las bolsas de bioseguridad y medios de cultivo asegurando flujo libre de vapor. "
                "Ejecutar ciclo estándar a 121 grados Celsius y 15 psi durante 20 minutos para material limpio o 30 minutos para inactivación de residuos biológicos."
            ),
        ),
        (
            "Operación Segura en Cabina de Bioseguridad Clase II",
            "1.1",
            "es",
            "Comité de Bioseguridad UCaldas",
            (
                "Encender la cabina de flujo laminar 15 minutos antes de iniciar el trabajo para purgar partículas del filtro HEPA y desinfectar la superficie con etanol al 70 por ciento. "
                "Mantener la compuerta frontal a la altura certificada evitando movimientos bruscos que rompan la cortina de aire frontal. "
                "Al finalizar, retirar los residuos infecciosos sellados, limpiar la mesa de acero inoxidable y activar la lámpara UV durante 20 minutos con la sala desocupada."
            ),
        ),
        (
            "Pesaje de Alta Precisión en Balanza Analítica",
            "1.0",
            "es",
            "Manual de Metrología Química",
            (
                "Comprobar que la burbuja de nivelación de la balanza analítica esté centrada y que las puertas corta-aires permanezcan cerradas durante la estabilización. "
                "Colocar el papel o navecilla de pesaje con pinzas limpias, esperar la lectura estable en 0.0000 g y tarar antes de adicionar el reactivo sólido. "
                "Registrar la masa exacta en miligramos evitando corrientes de aire o vibraciones en el mesón antivibratorio."
            ),
        ),
        (
            "Pipeteo de Precisión y Manejo de Microvolúmenes",
            "1.2",
            "es",
            "Manual de Buenas Prácticas de Laboratorio",
            (
                "Seleccionar la micropipeta adecuada al rango nominal de volumen y ajustar el dial sin sobrepasar los límites mecánicos inferior o superior. "
                "Pre-humedecer la punta estéril aspirando y dispensando una vez la solución para compensar presión de vapor, manteniendo la pipeta vertical al aspirar. "
                "Dispensar apoyando la punta contra la pared interna del microtubo hasta el segundo tope y desechar la punta en contenedor rígido."
            ),
        ),
    ]

    ids_prot: list[int] = []
    total_chunks = 0
    for nombre, version, idioma, fuente, texto in protocolos_data:
        res_p = insertar_protocolo_con_embeddings(
            nombre=nombre,
            texto=texto,
            version=version,
            idioma=idioma,
            fuente=fuente,
            estrategia_chunking="sentence-aware",
            modelo_embedding="all-MiniLM-L6-v2",
            max_caracteres=240,
        )
        ids_prot.append(res_p["id_protocolo"])
        total_chunks += res_p["total_chunks"]
    conteo["protocolo_estandar"] = len(ids_prot)
    conteo["embeddings_texto"] = total_chunks

    with _DB_LOCK:
        _asegurar_conexion()
        try:
            # 5. Experimentos (18), condiciones ambientales (18) y desechos (20)
            experimentos_spec = [
                (datetime(2026, 8, 18, 9, 0), ids_proy[6], ids_inv["Téc. Camila Vargas"], ids_prot[8], 24.2, 62.0, 784.50, "Agua condensada y cintas testigo autoclavadas", 0.650),
                (datetime(2026, 8, 25, 10, 30), ids_proy[6], ids_inv["Lic. Andrés Mejía"], ids_prot[9], 21.0, 47.0, 785.40, "Guantes de nitrilo y gasas con etanol", 0.410),
                (datetime(2026, 9, 4, 15, 15), ids_proy[2], ids_inv["Téc. Sebastián Rojas"], ids_prot[10], 20.1, 43.5, 786.00, "Navecillas de pesaje con trazas salinas", 0.085),
                (datetime(2026, 9, 12, 8, 20), ids_proy[7], ids_inv["Dr. Julián Castaño"], ids_prot[11], 20.5, 46.0, 785.80, "Puntas plásticas calibración gravimétrica", 0.290),
                (datetime(2026, 9, 22, 11, 10), ids_proy[0], ids_inv["Bact. Natalia Quintero"], ids_prot[5], 22.3, 53.0, 785.10, "Portaobjetos teñidos y papel absorbente", 0.320),
                (datetime(2026, 10, 2, 14, 0), ids_proy[4], ids_inv["Dr. Santiago Giraldo"], ids_prot[6], 19.6, 42.0, 786.40, "Mezcla residual acetonitrilo/agua HPLC", 1.850),
                (datetime(2026, 10, 12, 9, 30), ids_proy[0], ids_inv["Dra. Laura Estupiñán"], ids_prot[0], 21.5, 48.0, 785.20, "Puntas y microtubos PCR contaminados", 0.350),
                (datetime(2026, 10, 14, 14, 15), ids_proy[0], ids_inv["Dr. Mateo Noreña"], ids_prot[1], 22.0, 50.5, 784.80, "Gel de agarosa con trazas intercalantes", 0.420),
                (datetime(2026, 10, 20, 8, 45), ids_proy[0], ids_inv["Lic. Andrés Mejía"], ids_prot[2], 23.1, 55.0, 785.00, "Placas Petri con cultivo inactivado", 1.250),
                (datetime(2026, 10, 27, 16, 0), ids_proy[3], ids_inv["Dra. Valentina Ospina"], ids_prot[7], 21.2, 49.0, 785.60, "Microplacas ELISA y solución ácida de parada", 0.780),
                (datetime(2026, 11, 3, 11, 0), ids_proy[1], ids_inv["Dr. Mateo Noreña"], ids_prot[3], 20.4, 45.0, 786.10, "Solución residual de paraformaldehído", 0.180),
                (datetime(2026, 11, 10, 16, 10), ids_proy[2], ids_inv["Ing. Sofía Puerta"], ids_prot[4], 19.8, 44.2, 785.90, "Sobrenadante acuoso y etanol residual", 0.520),
                (datetime(2026, 11, 16, 9, 15), ids_proy[5], ids_inv["MSc. Daniela Montoya"], ids_prot[2], 22.8, 58.0, 784.90, "Caldo de cultivo con consorcio bacteriano", 1.400),
                (datetime(2026, 11, 19, 13, 40), ids_proy[5], ids_inv["Ing. Felipe Arango"], ids_prot[4], 20.9, 51.0, 785.30, "Sedimento de suelo y agua de lavado", 0.960),
                (datetime(2026, 11, 24, 10, 0), ids_proy[4], ids_inv["Dr. Santiago Giraldo"], ids_prot[6], 19.4, 41.5, 786.30, "Viales de vidrio con metanol residual", 1.120),
                (datetime(2026, 11, 28, 15, 25), ids_proy[3], ids_inv["Dra. Valentina Ospina"], ids_prot[7], 21.6, 48.5, 785.70, "Lavados PBS-Tween y puntas serológicas", 0.640),
                (datetime(2026, 12, 2, 8, 50), ids_proy[0], ids_inv["Dra. Laura Estupiñán"], ids_prot[0], 21.1, 47.5, 785.50, "Placas ópticas de 96 pocillos PCR selladas", 0.275),
                (datetime(2026, 12, 4, 11, 30), ids_proy[1], ids_inv["Bact. Natalia Quintero"], ids_prot[5], 22.1, 52.0, 785.20, "Alcohol-acetona residual de tinción Gram", 0.230),
            ]
            ids_exp: list[int] = []
            for fecha_ej, id_p, id_i, id_pr, temp, hum, pres, tipo_res, cant_res in experimentos_spec:
                cur.execute(
                    """
                    INSERT INTO public.experimento (fecha_ejecucion, id_proyecto, id_investigador, id_protocolo)
                    VALUES (%s, %s, %s, %s) RETURNING id_experimento;
                    """,
                    (fecha_ej, id_p, id_i, id_pr),
                )
                id_exp = cur.fetchone()[0]
                ids_exp.append(id_exp)

                cur.execute(
                    """
                    INSERT INTO public.condicion_ambiental (temperatura, humedad, presion, id_experimento)
                    VALUES (%s, %s, %s, %s);
                    """,
                    (temp, hum, pres, id_exp),
                )
                cur.execute(
                    """
                    INSERT INTO public.desecho (tipo_residuo, cantidad_residuo, id_experimento)
                    VALUES (%s, %s, %s);
                    """,
                    (tipo_res, cant_res, id_exp),
                )
            # 2 desechos adicionales en experimentos de alto volumen
            cur.execute(
                "INSERT INTO public.desecho (tipo_residuo, cantidad_residuo, id_experimento) VALUES (%s, %s, %s);",
                ("Filtros de jeringa PTFE 0.22 um contaminados", 0.145, ids_exp[5]),
            )
            cur.execute(
                "INSERT INTO public.desecho (tipo_residuo, cantidad_residuo, id_experimento) VALUES (%s, %s, %s);",
                ("Sobrenadante fijador paraformaldehído diluido", 0.210, ids_exp[10]),
            )
            conteo["experimento"] = len(ids_exp)
            conteo["condicion_ambiental"] = len(ids_exp)
            conteo["desecho"] = len(ids_exp) + 2

            # 6. Muestras (24) y resultados estructurados (30)
            muestras_spec = [
                ("Medio agar nutritivo esterilizado", ids_exp[0], [("Presión esterilización", 15.00, "psi")]),
                ("Hisopo control superficie cabina BSL-2", ids_exp[1], [("Conteo partículas", 0.00, "UFC/placa")]),
                ("Estándar sólido cloruro de sodio", ids_exp[2], [("Masa analítica", 250.42, "mg")]),
                ("Alícuota gravimétrica 100 uL agua", ids_exp[3], [("Exactitud volumen", 99.84, "uL"), ("Error relativo", 0.16, "%")]),
                ("Frotis mixto S. aureus + E. coli", ids_exp[4], [("Relación Gram+/Gram-", 1.25, "ratio")]),
                ("Extracto metanólico hoja andina A", ids_exp[5], [("Tiempo retención pico", 6.42, "min"), ("Concentración quercetina", 48.75, "mg/L")]),
                ("ADN genómico Klebsiella pneumoniae", ids_exp[6], [("Concentración ADN", 142.85, "ng/uL"), ("Ct amplificación", 18.40, "ciclos")]),
                ("Amplicón blaKPC 780 pb", ids_exp[7], [("Tamaño banda", 780.00, "pb")]),
                ("Hisopado clínico Escherichia coli", ids_exp[8], [("Conteo colonial", 2400.00, "UFC/mL")]),
                ("Suero paciente respiratorio S-01", ids_exp[9], [("Absorbancia ELISA 450nm", 1.8420, "OD"), ("Concentración IL-6", 68.50, "pg/mL")]),
                ("Cultivo celular endotelial BPAE", ids_exp[10], [("Viabilidad celular", 94.60, "%")]),
                ("Extracto ADN suelo volcánico", ids_exp[11], [("Pureza A260/A280", 1.91, "ratio"), ("Concentración ADN", 89.40, "ng/uL")]),
                ("Extracto ARN muestra control", ids_exp[11], [("Pureza A260/A280", 1.62, "ratio")]),
                ("Consorcio Pseudomonas suelo petróleo", ids_exp[12], [("Conteo colonial", 8500.00, "UFC/mL")]),
                ("Agua residual tratada biorreactor", ids_exp[13], [("Turbidez residual", 4.35, "NTU")]),
                ("Extracto polifenoles fruto nativo", ids_exp[14], [("Tiempo retención pico", 8.15, "min"), ("Concentración ácido gálico", 112.30, "mg/L")]),
                ("Suero paciente respiratorio S-02", ids_exp[15], [("Absorbancia ELISA 450nm", 0.4150, "OD"), ("Concentración IL-6", 12.20, "pg/mL")]),
                ("Suero control negativo sano", ids_exp[15], [("Absorbancia ELISA 450nm", 0.0890, "OD")]),
                ("ADN Pseudomonas aeruginosa cepa R4", ids_exp[16], [("Concentración ADN", 196.30, "ng/uL"), ("Ct amplificación", 16.20, "ciclos")]),
                ("ADN control negativo sin molde", ids_exp[16], [("Ct amplificación", 40.00, "ciclos")]),
                ("Frotis aislado urocultivo #18", ids_exp[17], [("Pureza cultivo", 99.00, "%")]),
                ("Plasma humano centrifugado P-11", ids_exp[11], [("Volumen sobrenadante", 1.45, "mL")]),
                ("Medio MacConkey lote control M-09", ids_exp[8], [("pH medio", 7.12, "pH")]),
                ("Amplicón gen 16S rRNA 1500 pb", ids_exp[7], [("Tamaño banda", 1500.00, "pb")]),
            ]
            ids_muestras: list[int] = []
            total_resultados_est = 0
            for tipo_m, id_e, metricas in muestras_spec:
                cur.execute(
                    "INSERT INTO public.muestra (tipo_muestra, id_experimento) VALUES (%s, %s) RETURNING id_muestra;",
                    (tipo_m, id_e),
                )
                id_m = cur.fetchone()[0]
                ids_muestras.append(id_m)
                for metrica, valor, unidad in metricas:
                    cur.execute(
                        """
                        INSERT INTO public.resultado_estructurado (metrica, valor_numerico, unidad, id_muestra)
                        VALUES (%s, %s, %s, %s);
                        """,
                        (metrica, valor, unidad, id_m),
                    )
                    total_resultados_est += 1
            conteo["muestra"] = len(ids_muestras)
            conteo["resultado_estructurado"] = total_resultados_est

            # 7. Reactivos (12), lotes (18) y consumos (22)
            reactivos_spec = [
                ("Bromuro de etidio", "1239-45-8", 5),
                ("Azida de sodio", "26628-22-8", 5),
                ("Paraformaldehído", "30525-89-4", 4),
                ("Ácido clorhídrico 37%", "7647-01-0", 4),
                ("Acetonitrilo grado HPLC", "75-05-8", 3),
                ("Metanol anhidro", "67-56-1", 4),
                ("Etanol absoluto", "64-17-5", 3),
                ("Cristal violeta", "548-62-9", 2),
                ("Safranina O", "477-73-6", 2),
                ("Buffer Tris-Acetato-EDTA (TAE)", "77-86-1", 2),
                ("Agarosa grado biología molecular", "9012-36-6", 1),
                ("Agua grado PCR libre de nucleasas", "7732-18-5", 1),
            ]
            ids_react: dict[str, int] = {}
            for nom_r, cas, peligro in reactivos_spec:
                cur.execute(
                    """
                    INSERT INTO public.reactivo (nombre_cientifico, cas_numero, nivel_peligro)
                    VALUES (%s, %s, %s) RETURNING id_reactivo;
                    """,
                    (nom_r, cas, peligro),
                )
                ids_react[nom_r] = cur.fetchone()[0]
            conteo["reactivo"] = len(ids_react)

            lotes_spec = [
                (25.000, date(2026, 11, 15), "Gabinete Seguridad A1", ids_react["Bromuro de etidio"]),
                (15.000, date(2028, 4, 10), "Gabinete Seguridad A2", ids_react["Bromuro de etidio"]),
                (50.000, date(2026, 10, 1), "Gabinete Tóxicos T1", ids_react["Azida de sodio"]),
                (500.000, date(2027, 6, 30), "Gabinete Químico B2", ids_react["Paraformaldehído"]),
                (1000.000, date(2027, 1, 15), "Gabinete Ácidos AC1", ids_react["Ácido clorhídrico 37%"]),
                (4000.000, date(2028, 2, 28), "Campana Solventes S1", ids_react["Acetonitrilo grado HPLC"]),
                (0.000, date(2026, 9, 30), "Campana Solventes S1", ids_react["Acetonitrilo grado HPLC"]),
                (2500.000, date(2027, 11, 20), "Campana Solventes S2", ids_react["Metanol anhidro"]),
                (2500.000, date(2028, 3, 15), "Estante Inflamables C1", ids_react["Etanol absoluto"]),
                (1000.000, date(2026, 12, 28), "Estante Inflamables C2", ids_react["Etanol absoluto"]),
                (250.000, date(2027, 8, 12), "Estante Microbiología M1", ids_react["Cristal violeta"]),
                (250.000, date(2027, 8, 12), "Estante Microbiología M1", ids_react["Safranina O"]),
                (1000.000, date(2027, 9, 1), "Estante Reactivos D3", ids_react["Buffer Tris-Acetato-EDTA (TAE)"]),
                (500.000, date(2026, 12, 18), "Estante Reactivos D3", ids_react["Buffer Tris-Acetato-EDTA (TAE)"]),
                (250.000, date(2027, 12, 20), "Estante Reactivos D1", ids_react["Agarosa grado biología molecular"]),
                (120.000, date(2026, 12, 20), "Estante Reactivos D2", ids_react["Agarosa grado biología molecular"]),
                (500.000, date(2028, 6, 1), "Congelador Biología F1", ids_react["Agua grado PCR libre de nucleasas"]),
                (100.000, date(2027, 3, 10), "Congelador Biología F2", ids_react["Agua grado PCR libre de nucleasas"]),
            ]
            ids_lote: list[int] = []
            for cant, cad, ubic, r_id in lotes_spec:
                cur.execute(
                    """
                    INSERT INTO public.lote_reactivo (cantidad, caducidad, ubicacion, reactivo_id)
                    VALUES (%s, %s, %s, %s) RETURNING id_lote_reactivo;
                    """,
                    (cant, cad, ubic, r_id),
                )
                ids_lote.append(cur.fetchone()[0])
            conteo["lote_reactivo"] = len(ids_lote)

            consumos_spec = [
                (ids_lote[8], ids_exp[1], 120.000),
                (ids_lote[17], ids_exp[3], 10.000),
                (ids_lote[10], ids_exp[4], 15.000),
                (ids_lote[11], ids_exp[4], 12.000),
                (ids_lote[8], ids_exp[4], 30.000),
                (ids_lote[5], ids_exp[5], 350.000),
                (ids_lote[7], ids_exp[5], 80.000),
                (ids_lote[16], ids_exp[6], 25.000),
                (ids_lote[0], ids_exp[7], 0.050),
                (ids_lote[14], ids_exp[7], 1.500),
                (ids_lote[12], ids_exp[7], 100.000),
                (ids_lote[16], ids_exp[7], 50.000),
                (ids_lote[4], ids_exp[9], 20.000),
                (ids_lote[2], ids_exp[9], 0.200),
                (ids_lote[3], ids_exp[10], 12.000),
                (ids_lote[8], ids_exp[11], 45.000),
                (ids_lote[5], ids_exp[14], 420.000),
                (ids_lote[7], ids_exp[14], 95.000),
                (ids_lote[4], ids_exp[15], 18.000),
                (ids_lote[16], ids_exp[16], 32.000),
                (ids_lote[10], ids_exp[17], 10.000),
                (ids_lote[11], ids_exp[17], 10.000),
            ]
            for id_l, id_e, cant_u in consumos_spec:
                cur.execute(
                    """
                    INSERT INTO public.consumo_lote_reactivo (id_lote_reactivo, id_experimento, cantidad_usada)
                    VALUES (%s, %s, %s);
                    """,
                    (id_l, id_e, cant_u),
                )
            conteo["consumo_lote_reactivo"] = len(consumos_spec)

            # 8. Equipos (11), registros de uso (24) y mantenimientos (14)
            equipos_spec = [
                ("Termociclador PCR", "Eppendorf Mastercycler Pro S"),
                ("Centrífuga Refrigerada de Mesa", "Thermo Scientific Megafuge 8"),
                ("Microscopio de Fluorescencia", "Nikon Eclipse Ti2"),
                ("Espectrofotómetro UV-Vis", "Shimadzu UV-1900i"),
                ("Microscopio Óptico Binocular", "Nikon Alphaphot YS2"),
                ("Cromatógrafo Líquido HPLC", "Agilent 1260 Infinity II"),
                ("Lector de Microplacas ELISA", "BioTek ELx800"),
                ("Autoclave Vertical de Vapor", "Tuttnauer 3870EL"),
                ("Cabina de Bioseguridad Clase II", "ESCO Airstream AC2-4S8"),
                ("Balanza Analítica de Precisión", "Mettler Toledo AE-260"),
                ("Juego de Micropipetas Calibradas", "Gilson Pipetman L P20/P200/P1000"),
            ]
            ids_eq: list[int] = []
            for nom_eq, mod_eq in equipos_spec:
                cur.execute(
                    "INSERT INTO public.equipo_laboratorio (nombre, modelo) VALUES (%s, %s) RETURNING id_equipo;",
                    (nom_eq, mod_eq),
                )
                ids_eq.append(cur.fetchone()[0])
            conteo["equipo_laboratorio"] = len(ids_eq)

            usos_spec = [
                (date(2026, 8, 18), time(9, 0), ids_eq[7], ids_inv["Téc. Camila Vargas"]),
                (date(2026, 8, 25), time(10, 30), ids_eq[8], ids_inv["Lic. Andrés Mejía"]),
                (date(2026, 9, 4), time(15, 15), ids_eq[9], ids_inv["Téc. Sebastián Rojas"]),
                (date(2026, 9, 12), time(8, 20), ids_eq[10], ids_inv["Dr. Julián Castaño"]),
                (date(2026, 9, 12), time(8, 55), ids_eq[9], ids_inv["Dr. Julián Castaño"]),
                (date(2026, 9, 22), time(11, 10), ids_eq[4], ids_inv["Bact. Natalia Quintero"]),
                (date(2026, 10, 2), time(14, 0), ids_eq[5], ids_inv["Dr. Santiago Giraldo"]),
                (date(2026, 10, 12), time(9, 30), ids_eq[0], ids_inv["Dra. Laura Estupiñán"]),
                (date(2026, 10, 12), time(9, 35), ids_eq[10], ids_inv["Dra. Laura Estupiñán"]),
                (date(2026, 10, 14), time(14, 15), ids_eq[0], ids_inv["Dr. Mateo Noreña"]),
                (date(2026, 10, 20), time(8, 45), ids_eq[8], ids_inv["Lic. Andrés Mejía"]),
                (date(2026, 10, 20), time(9, 15), ids_eq[7], ids_inv["Téc. Camila Vargas"]),
                (date(2026, 10, 27), time(16, 0), ids_eq[6], ids_inv["Dra. Valentina Ospina"]),
                (date(2026, 11, 3), time(11, 0), ids_eq[2], ids_inv["Dr. Mateo Noreña"]),
                (date(2026, 11, 10), time(16, 10), ids_eq[1], ids_inv["Ing. Sofía Puerta"]),
                (date(2026, 11, 10), time(16, 35), ids_eq[3], ids_inv["Ing. Sofía Puerta"]),
                (date(2026, 11, 15), time(10, 20), ids_eq[1], ids_inv["Téc. Camila Vargas"]),
                (date(2026, 11, 16), time(9, 15), ids_eq[8], ids_inv["MSc. Daniela Montoya"]),
                (date(2026, 11, 19), time(13, 40), ids_eq[1], ids_inv["Ing. Felipe Arango"]),
                (date(2026, 11, 24), time(10, 0), ids_eq[5], ids_inv["Dr. Santiago Giraldo"]),
                (date(2026, 11, 28), time(15, 25), ids_eq[6], ids_inv["Dra. Valentina Ospina"]),
                (date(2026, 12, 2), time(8, 50), ids_eq[0], ids_inv["Dra. Laura Estupiñán"]),
                (date(2026, 12, 4), time(11, 30), ids_eq[4], ids_inv["Bact. Natalia Quintero"]),
                (date(2026, 12, 5), time(14, 45), ids_eq[3], ids_inv["Téc. Sebastián Rojas"]),
            ]
            for f_uso, h_uso, id_eq, id_i in usos_spec:
                cur.execute(
                    """
                    INSERT INTO public.registro_uso_equipo (fecha, hora_de_uso, id_equipo, id_investigador)
                    VALUES (%s, %s, %s, %s);
                    """,
                    (f_uso, h_uso, id_eq, id_i),
                )
            conteo["registro_uso_equipo"] = len(usos_spec)

            mantenimientos_spec = [
                (date(2026, 5, 14), ids_eq[0]),
                (date(2026, 8, 20), ids_eq[0]),
                (date(2026, 9, 10), ids_eq[1]),
                (date(2026, 10, 5), ids_eq[2]),
                (date(2026, 11, 1), ids_eq[3]),
                (date(2026, 7, 19), ids_eq[4]),
                (date(2026, 9, 25), ids_eq[5]),
                (date(2026, 11, 22), ids_eq[5]),
                (date(2026, 10, 12), ids_eq[6]),
                (date(2026, 6, 30), ids_eq[7]),
                (date(2026, 11, 18), ids_eq[7]),
                (date(2026, 8, 3), ids_eq[8]),
                (date(2026, 9, 1), ids_eq[9]),
                (date(2026, 9, 10), ids_eq[10]),
            ]
            for f_mant, id_eq in mantenimientos_spec:
                cur.execute(
                    "INSERT INTO public.mantenimiento_equipo (fecha, id_equipo) VALUES (%s, %s);",
                    (f_mant, id_eq),
                )
            conteo["mantenimiento_equipo"] = len(mantenimientos_spec)
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    # 9. Imágenes reales (14) + embeddings CLIP (512 dims)
    imagenes_spec = [
        (ids_prot[0], ids_muestras[6], "data/imagenes_lab/termociclador_pcr.jpg", "Termociclador Eppendorf Mastercycler Pro S instalado en el mesón para reacciones de amplificación PCR."),
        (ids_prot[1], ids_muestras[7], "data/imagenes_lab/electroforesis_uv.jpg", "Gel de agarosa iluminado con luz ultravioleta mostrando bandas fluorescentes de ADN y cebadores PCR."),
        (ids_prot[2], ids_muestras[8], "data/imagenes_lab/cultivo_placa_petri.jpg", "Placa de Petri con medio agar y colonias bacterianas aisladas tras 24 horas de incubación."),
        (ids_prot[3], ids_muestras[10], "data/imagenes_lab/celulas_fluorescencia.jpg", "Microscopía de fluorescencia de células endoteliales con núcleos azules DAPI, microtúbulos verdes y actina roja."),
        (ids_prot[4], ids_muestras[11], "data/imagenes_lab/centrifuga_laboratorio.jpg", "Centrífuga de mesa de laboratorio utilizada para separación diferencial de muestras en microtubos."),
        (ids_prot[4], ids_muestras[12], "data/imagenes_lab/espectrofotometro_uv.jpg", "Espectrofotómetro UV-Vis en operación para cuantificación de absorbancia a 260 y 280 nm."),
        (ids_prot[5], ids_muestras[4], "data/imagenes_lab/tincion_gram.jpg", "Microscopía óptica de tinción de Gram mixta con cocos Gram positivos púrpura y bacilos Gram negativos rojos."),
        (ids_prot[5], ids_muestras[20], "data/imagenes_lab/microscopio_optico.jpg", "Microscopio óptico binocular Nikon Alphaphot con objetivos de inmersión para análisis histológico y microbiológico."),
        (ids_prot[6], ids_muestras[5], "data/imagenes_lab/cromatografo_hplc.jpg", "Sistema modular de cromatografía líquida HPLC para separación y cuantificación de metabolitos."),
        (ids_prot[7], ids_muestras[9], "data/imagenes_lab/microplaca_elisa_96.jpg", "Microplaca de 96 pocillos con gradiente colorimétrico utilizada en ensayos ELISA cuantitativos."),
        (ids_prot[8], ids_muestras[0], "data/imagenes_lab/autoclave_esterilizacion.jpg", "Autoclave vertical de laboratorio para esterilización por vapor húmedo a 121 grados Celsius y 15 psi."),
        (ids_prot[9], ids_muestras[1], "data/imagenes_lab/cabina_bioseguridad.jpg", "Cabina de bioseguridad biológica Clase II Tipo A2 con flujo laminar y filtro HEPA para manipulación estéril."),
        (ids_prot[10], ids_muestras[2], "data/imagenes_lab/balanza_analitica.jpg", "Balanza analítica electrónica Mettler AE-260 con cabina corta-aires para pesaje de precisión en miligramos."),
        (ids_prot[11], ids_muestras[3], "data/imagenes_lab/micropipeta_dosificacion.jpg", "Investigadora dosificando microvolúmenes con micropipeta automática calibrada sobre microtubos."),
    ]
    ids_imgs: list[int] = []
    for id_pr, id_m, ruta, desc in imagenes_spec:
        res_img = insertar_imagen_con_embedding(
            id_protocolo=id_pr,
            id_muestra=id_m,
            ruta_archivo=ruta,
            descripcion=desc,
            modelo_embedding="clip-vit-base-patch32",
        )
        ids_imgs.append(res_img["id_img"])
    conteo["imagenes"] = len(ids_imgs)
    conteo["embeddings_imagen"] = len(ids_imgs)

    # 10. Consultas históricas (10) + query_embeddings + resultados + evaluaciones
    consultas_spec = [
        (ids_inv["Dra. Laura Estupiñán"], "¿A qué temperatura se hace la desnaturalización inicial del protocolo de PCR?", [{"id_protocolo": ids_prot[0], "score_similitud": 0.91840}], (0.960, 0.945, 0.920)),
        (ids_inv["Dr. Mateo Noreña"], "Muéstrame imágenes de microscopía de fluorescencia celular con núcleos azules DAPI", [{"id_img": ids_imgs[3], "score_similitud": 0.88420}], (0.950, 0.930, 0.900)),
        (ids_inv["Ing. Sofía Puerta"], "¿Qué relación A260/A280 indica alta pureza del ADN en espectrofotometría?", [{"id_protocolo": ids_prot[4], "score_similitud": 0.89710}], (0.940, 0.915, 0.885)),
        (ids_inv["Bact. Natalia Quintero"], "¿Cómo se diferencian las bacterias Gram positivas y Gram negativas en tinción de Gram?", [{"id_protocolo": ids_prot[5], "score_similitud": 0.93150}, {"id_img": ids_imgs[6], "score_similitud": 0.84100}], (0.970, 0.955, 0.940)),
        (ids_inv["Dr. Santiago Giraldo"], "¿Cuál es el flujo de fase móvil y longitud de onda del detector en HPLC?", [{"id_protocolo": ids_prot[6], "score_similitud": 0.90620}, {"id_img": ids_imgs[8], "score_similitud": 0.81250}], (0.935, 0.920, 0.895)),
        (ids_inv["Dra. Valentina Ospina"], "¿A qué longitud de onda se lee el sustrato TMB en las microplacas ELISA?", [{"id_protocolo": ids_prot[7], "score_similitud": 0.91200}, {"id_img": ids_imgs[9], "score_similitud": 0.82900}], (0.945, 0.925, 0.910)),
        (ids_inv["Téc. Camila Vargas"], "¿Cuánto tiempo se esterilizan residuos biológicos en autoclave a 121 grados?", [{"id_protocolo": ids_prot[8], "score_similitud": 0.92400}, {"id_img": ids_imgs[10], "score_similitud": 0.80500}], (0.955, 0.940, 0.925)),
        (ids_inv["Lic. Andrés Mejía"], "¿Qué procedimiento se sigue con la lámpara UV al terminar en la cabina de bioseguridad?", [{"id_protocolo": ids_prot[9], "score_similitud": 0.90120}, {"id_img": ids_imgs[11], "score_similitud": 0.81900}], (0.930, 0.910, 0.890)),
        (ids_inv["Téc. Sebastián Rojas"], "¿Cómo se debe nivelar y tarar la balanza analítica antes de pesar?", [{"id_protocolo": ids_prot[10], "score_similitud": 0.88950}, {"id_img": ids_imgs[12], "score_similitud": 0.83400}], (0.925, 0.905, 0.880)),
        (ids_inv["Dr. Julián Castaño"], "¿Para qué sirve pre-humedecer la punta en el protocolo de micropipetas?", [{"id_protocolo": ids_prot[11], "score_similitud": 0.89340}, {"id_img": ids_imgs[13], "score_similitud": 0.82600}], (0.950, 0.935, 0.915)),
    ]
    ids_consultas: list[int] = []
    total_res_rag = 0
    for id_i, preg, res_list, (faith, rel, rec) in consultas_spec:
        res_q = registrar_consulta_rag(
            id_investigador=id_i,
            texto_pregunta=preg,
            modelo_texto="all-MiniLM-L6-v2",
            incluir_clip_texto=True,
            resultados_encontrados=res_list,
        )
        id_c = res_q["id_consulta"]
        ids_consultas.append(id_c)
        total_res_rag += res_q["total_resultados"]
        with _DB_LOCK:
            _asegurar_conexion()
            cur.execute(
                """
                INSERT INTO public.evaluaciones
                    (id_consulta, faithfulness, answer_relevancy, context_recall, modelo_eval)
                VALUES (%s, %s, %s, %s, %s);
                """,
                (id_c, faith, rel, rec, "ragas-gemini-eval"),
            )
            conn.commit()
    conteo["consultas"] = len(ids_consultas)
    conteo["query_embeddings"] = len(ids_consultas)
    conteo["resultados"] = total_res_rag
    conteo["evaluaciones"] = len(ids_consultas)

    return conteo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingesta de datos de prueba LIMS + RAG (texto + imágenes CLIP).")
    parser.add_argument("--reset", action="store_true", help="Vacía las tablas antes de insertar.")
    args = parser.parse_args()
    resumen = ejecutar_ingesta(reset=args.reset)
    if resumen:
        print("=== INGESTA COMPLETADA ===")
        for tabla, total in resumen.items():
            print(f"  {tabla}: {total} registros")
