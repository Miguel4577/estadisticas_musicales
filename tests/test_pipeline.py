"""Pruebas de extremo a extremo con el backend sintético: ingesta → búsqueda → router → RAG → evaluación."""
from datetime import date

import pytest

from music_stats import asistente, busqueda, evaluacion, ingesta, rag, recomendar, router
from music_stats.db import consultar, escalar


def test_ingesta_es_idempotente(conn, emb, base):
    antes = {t: escalar(conn, f"SELECT count(*) FROM {t}") for t in
             ("cancion", "letra", "fragmento_letra", "embedding_texto", "embedding_imagen", "embedding_audio", "interaccion_usuario")}
    r = ingesta.ingestar(conn, base, emb)
    despues = {t: escalar(conn, f"SELECT count(*) FROM {t}") for t in antes}
    assert antes == despues
    assert sum(r["fragmentos"].values()) == 0 and sum(r["embeddings"].values()) == 0


def test_cobertura_vectorial_completa(conn):
    """Nada queda sin vector: coherencia entre lo relacional y lo vectorial."""
    assert escalar(conn, "SELECT count(*) FROM fragmento_letra f WHERE NOT EXISTS (SELECT 1 FROM embedding_texto e WHERE e.id_fragmento=f.id_fragmento)") == 0
    assert escalar(conn, "SELECT count(*) FROM imagen i WHERE NOT EXISTS (SELECT 1 FROM embedding_imagen e WHERE e.id_imagen=i.id_imagen)") == 0
    assert escalar(conn, "SELECT count(*) FROM archivo_audio a WHERE NOT EXISTS (SELECT 1 FROM embedding_audio e WHERE e.id_audio=a.id_audio)") == 0
    assert escalar(conn, "SELECT count(*) FROM embedding_texto e LEFT JOIN fragmento_letra f USING (id_fragmento) WHERE f.id_fragmento IS NULL") == 0


def test_los_coros_repetidos_no_generan_fragmentos_duplicados(conn):
    dup = escalar(conn, "SELECT count(*) FROM (SELECT 1 FROM fragmento_letra GROUP BY id_letra, id_estrategia, hash_texto HAVING count(*)>1) x")
    assert dup == 0
    # y la deduplicación sí ocurrió: verse_aware tiene menos fragmentos que sin deduplicar
    id_l, texto = consultar(conn, "SELECT id_letra, texto FROM letra ORDER BY id_letra LIMIT 1")[0]
    ide = escalar(conn, "SELECT id_estrategia FROM estrategia_chunking WHERE nombre='verse_aware'")
    sin_dedup = len(range(0, len([l for l in texto.splitlines() if l.strip()]), 3))
    assert escalar(conn, "SELECT count(*) FROM fragmento_letra WHERE id_letra=%s AND id_estrategia=%s", (id_l, ide)) < sin_dedup


def test_buscar_letras_deja_rastro_completo(conn, emb):
    r = busqueda.buscar_letras(conn, emb, "Quiero canciones sobre el mar, las olas y la playa", k=5)
    assert 0 < len(r["resultados"]) <= 5
    sims = [x.similitud for x in r["resultados"]]
    assert sims == sorted(sims, reverse=True)
    idc = r["id_consulta"]
    assert escalar(conn, "SELECT count(*) FROM embedding_consulta_texto WHERE id_consulta=%s", (idc,)) == 1
    filas = consultar(conn, "SELECT id_fragmento, id_embedding_texto, tipo_recuperacion FROM resultado_busqueda WHERE id_consulta=%s", (idc,))
    assert len(filas) == len(r["resultados"])
    assert all(f[0] and f[1] and f[2] == "vectorial" for f in filas)
    assert escalar(conn, "SELECT id_estrategia FROM consulta WHERE id_consulta=%s", (idc,)) is not None


def test_buscar_letras_con_filtro_idioma_es_hibrida(conn, emb):
    r = busqueda.buscar_letras(conn, emb, "canciones sobre la lluvia", k=10, codigo_iso="en")
    assert r["tipo"] == "hibrida"
    assert escalar(conn, "SELECT tipo_consulta FROM consulta WHERE id_consulta=%s", (r["id_consulta"],)) == "hibrida"
    for x in r["resultados"]:
        assert escalar(conn, "SELECT count(*) FROM letra l JOIN idioma i USING (id_idioma) WHERE l.id_cancion=%s AND i.codigo_iso='en'", (x.id_cancion,)) >= 1


def test_busqueda_semantica_prefiere_el_tema_correcto(conn, emb):
    """El ground truth sintético permite verificar que el tema pedido domina el top-5.
    El backend sintético no es multilingüe: se prueban los temas que tienen ≥2 canciones en español."""
    from music_stats.corpus import LEX
    candidatos = consultar(conn, """SELECT t.nombre, count(DISTINCT l.id_cancion) FROM letra l JOIN idioma i USING (id_idioma)
                                      JOIN cancion_tema ct ON ct.id_cancion=l.id_cancion AND ct.metodo_asignacion='metadatos'
                                      JOIN tema t USING (id_tema) WHERE i.codigo_iso='es' GROUP BY 1 HAVING count(DISTINCT l.id_cancion) >= 2""")
    assert len(candidatos) >= 2
    for tema, n in candidatos:
        q = "Quiero canciones sobre " + ", ".join(LEX["es"][tema][:3])
        r = busqueda.buscar_letras(conn, emb, q, k=5, estrategia=None)
        temas = [escalar(conn, "SELECT t.nombre FROM cancion_tema ct JOIN tema t USING (id_tema) WHERE ct.id_cancion=%s AND ct.metodo_asignacion='metadatos'", (x.id_cancion,)) for x in r["resultados"]]
        assert temas.count(tema) >= 2, f"{tema}: {temas}"
        assert temas[0] == tema


def test_portadas_por_color(conn, emb):
    import re
    colores = {re.search(r"color (\w+) con", d).group(1) for (d,) in consultar(conn, "SELECT descripcion FROM imagen")}
    assert len(colores) >= 2
    for color in sorted(colores):
        r = busqueda.buscar_portadas(conn, emb, f"portada {color}", k=1)
        assert f"color {color} con" in r["resultados"][0].texto, f"{color}: {r['resultados'][0].texto}"
    assert escalar(conn, "SELECT count(*) FROM embedding_consulta_clip") >= len(colores)


def test_portada_por_imagen_devuelve_la_misma_portada(conn, emb, base):
    ruta, id_img = consultar(conn, "SELECT ruta_archivo, id_imagen FROM imagen ORDER BY id_imagen LIMIT 1")[0]
    r = busqueda.buscar_portadas_por_imagen(conn, emb, base / ruta, k=3)
    assert r["resultados"][0].extra["id_imagen"] == id_img and r["resultados"][0].similitud > 0.999
    assert escalar(conn, "SELECT tipo_consulta FROM consulta WHERE id_consulta=%s", (r["id_consulta"],)) == "imagen"


def test_audio_similar_encuentra_la_cancion_consultada(conn, emb, base):
    ruta, id_c = consultar(conn, "SELECT ubicacion_archivo, id_cancion FROM archivo_audio ORDER BY id_audio LIMIT 1")[0]
    r = busqueda.buscar_audio_similar(conn, emb, base / ruta, k=3)
    assert r["resultados"][0].id_cancion == id_c and r["resultados"][0].similitud > 0.999
    assert escalar(conn, "SELECT count(*) FROM resultado_busqueda WHERE id_consulta=%s AND id_embedding_audio IS NOT NULL", (r["id_consulta"],)) == len(r["resultados"])
    assert escalar(conn, "SELECT count(*) FROM embedding_consulta_audio WHERE id_consulta=%s", (r["id_consulta"],)) == 1


def test_idioma_y_fechas_es_sql_sin_embeddings(conn):
    r = busqueda.canciones_por_idioma_y_fechas(conn, "es", date(1900, 1, 1), date(2100, 1, 1), limite=5)
    assert 0 < len(r["resultados"]) <= 5 and r["tipo"] == "sql"
    assert escalar(conn, "SELECT count(*) FROM resultado_busqueda WHERE id_consulta=%s AND tipo_recuperacion='sql' AND num_nonnulls(id_embedding_texto,id_embedding_imagen,id_embedding_audio)=0", (r["id_consulta"],)) == len(r["resultados"])


def test_router_elige_la_ruta_correcta(conn, base):
    assert router.enrutar(conn, "canciones en español entre 1990 y 2010").tipo == "idioma_fechas"
    assert router.enrutar(conn, "portadas rojas").tipo == "portadas"
    assert router.enrutar(conn, "algo parecido", base / "audios" / "1.wav").tipo == "audio"
    assert router.enrutar(conn, "se parece", base / "portadas" / "1.png").tipo == "imagen"
    r = router.enrutar(conn, "letras sobre la lluvia en inglés")
    assert r.tipo == "letras" and r.params["codigo_iso"] == "en"
    genero = consultar(conn, "SELECT id_genero, nombre FROM genero WHERE nombre='Rock'")[0]
    con = router.enrutar(conn, "canciones de rock sobre el mar")
    sin = router.enrutar(conn, "canciones sobre el mar sin rock")
    assert con.params["id_genero"] == genero[0] and con.params["excluir_genero"] is False
    assert sin.params["id_genero"] == genero[0] and sin.params["excluir_genero"] is True


def test_preguntar_guarda_respuesta_y_contexto(conn, emb):
    r = asistente.preguntar(conn, emb, "canciones sobre el mar y las olas", k=4)
    idr = r["respuesta"]["id_respuesta"]
    assert r["respuesta"]["modelo_llm"] == "plantilla-sin-llm"
    n = escalar(conn, "SELECT count(*) FROM respuesta_contexto WHERE id_respuesta=%s", (idr,))
    assert n == len(r["consulta"]["resultados"]) > 0
    orden = [o for (o,) in consultar(conn, "SELECT orden FROM respuesta_contexto WHERE id_respuesta=%s ORDER BY orden", (idr,))]
    assert orden == list(range(1, n + 1))


def test_respuesta_sin_resultados_no_inventa(conn):
    assert "No encontré" in rag.PlantillaSinLLM().generar("x", [])


def test_interaccion_enlazada_a_resultado(conn, emb):
    u = escalar(conn, "SELECT min(id_usuario) FROM usuario")
    r = busqueda.buscar_letras(conn, emb, "canciones sobre la ciudad", k=3, id_usuario=u)
    top = r["resultados"][0]
    id_i = busqueda.registrar_interaccion(conn, u, top.id_cancion, "reproduccion", top.id_resultado, 120, True, "busqueda")
    conn.commit()
    assert escalar(conn, "SELECT id_resultado FROM interaccion_usuario WHERE id_interaccion=%s", (id_i,)) == top.id_resultado


def test_evaluacion_supera_ampliamente_al_azar(conn, emb):
    res = evaluacion.comparar_estrategias(conn, emb, k=5, con_respuesta=True)
    assert {r["estrategia"] for r in res} == {"fixed_size", "verse_aware", "semantic"}
    azar = escalar(conn, "SELECT avg(c) FROM (SELECT count(*)::float / (SELECT count(*) FROM cancion) c FROM pregunta_evaluacion_cancion GROUP BY id_pregunta) x")
    for r in res:
        assert r["preguntas"] == 32 and r["precision"] > 2 * azar and r["mrr"] > 0.5, r
    assert escalar(conn, "SELECT count(*) FROM evaluacion_rag WHERE modelo_evaluacion=%s", (evaluacion.MODELO_EVALUACION,)) >= 96
    m = {f[0]: f for f in consultar(conn, "SELECT * FROM fn_metricas_rag(NULL, NULL, 'plantilla-sin-llm')")}
    assert m["plantilla-sin-llm"][3] is None and m["plantilla-sin-llm"][5] is not None   # faithfulness sin juez LLM = NULL


def test_experimento_chunking_en_memoria_no_escribe_en_la_bd(conn, emb, tmp_path):
    antes = escalar(conn, "SELECT count(*) FROM fragmento_letra")
    filas = evaluacion.experimento_chunking(conn, emb, umbrales=[0.5, 0.78], k=5, salida=tmp_path / "exp.csv")
    assert [f["configuracion"] for f in filas] == ["fixed_size", "verse_aware", "semantic@0.50", "semantic@0.78"]
    assert (tmp_path / "exp.csv").exists() and escalar(conn, "SELECT count(*) FROM fragmento_letra") == antes
    # El umbral cambia la fragmentación. (No es monótono tras deduplicar: con cortes más cortos los
    # coros repetidos coinciden entre sí y se eliminan más; la monotonía se prueba en test_unidad.)
    assert filas[3]["fragmentos"] != filas[2]["fragmentos"] and min(f["fragmentos"] for f in filas) > 0


def test_editar_una_letra_regenera_sus_vectores(conn, emb):
    idl = escalar(conn, "SELECT id_letra FROM letra ORDER BY id_letra LIMIT 1")
    antes = escalar(conn, "SELECT count(*) FROM embedding_texto e JOIN fragmento_letra f USING (id_fragmento) WHERE f.id_letra=%s", (idl,))
    assert antes > 0
    with conn.cursor() as cur:
        cur.execute("UPDATE letra SET texto = texto || E'\\nUna línea nueva sobre el mar' WHERE id_letra=%s", (idl,))
    conn.commit()
    assert escalar(conn, "SELECT count(*) FROM fragmento_letra WHERE id_letra=%s", (idl,)) == 0       # invalidado por el trigger
    ingesta.fragmentar_letras(conn, emb)
    ingesta.vectorizar_texto(conn, emb)
    despues = escalar(conn, "SELECT count(*) FROM embedding_texto e JOIN fragmento_letra f USING (id_fragmento) WHERE f.id_letra=%s", (idl,))
    assert despues >= antes - 3 and despues > 0


def test_recomendar_wrapper(conn):
    u = escalar(conn, "SELECT id_usuario FROM interaccion_usuario GROUP BY 1 ORDER BY count(*) DESC LIMIT 1")
    r = recomendar.recomendar(conn, u, 5)
    assert len(r) == 5 and r[0]["puntaje"] >= r[-1]["puntaje"] and all(x["motivo"] for x in r)
