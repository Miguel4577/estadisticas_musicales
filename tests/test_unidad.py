"""Pruebas sin base de datos: chunking, métricas, embeddings, generador y router de fechas."""
import numpy as np

from music_stats import chunking, corpus
from music_stats.embeddings import AudioSintetico, ClipSintetico, TextoSintetico
from music_stats.evaluacion import metricas
from music_stats.router import detectar_idioma, extraer_fechas


def test_fixed_size_solapa_y_cubre_todo():
    texto = " ".join(f"w{i}" for i in range(150))
    fr = chunking.fixed_size(texto, 64, 16)
    assert [(f.token_inicio, f.token_fin) for f in fr] == [(0, 63), (48, 111), (96, 149)]
    assert fr[1].texto.split()[:16] == fr[0].texto.split()[-16:]


def test_verse_aware_respeta_lineas_y_solapa_una():
    texto = "\n".join(f"linea {i}" for i in range(1, 8))
    fr = chunking.verse_aware(texto, 4, 1)
    assert fr[0].texto.splitlines() == ["linea 1", "linea 2", "linea 3", "linea 4"]
    assert fr[1].texto.splitlines()[0] == "linea 4"


def test_chunking_elimina_coros_repetidos():
    coro = "estribillo uno\nestribillo dos\nestribillo tres\nestribillo cuatro"
    texto = f"{coro}\n\n{coro}\n\n{coro}"
    fr = chunking.verse_aware(texto, 4, 1)
    huellas = [chunking.huella(f.texto) for f in fr]
    assert len(huellas) == len(set(huellas))


def test_semantic_corta_cuando_cambia_el_tema():
    def embed(lineas):
        return np.array([[1.0, 0.0] if "mar" in l else [0.0, 1.0] for l in lineas])
    texto = "mar uno\nmar dos\nmar tres\nciudad uno\nciudad dos\nciudad tres"
    fr = chunking.semantic(texto, embed, umbral=0.78, min_lineas=2, max_lineas=8)
    assert [f.texto.count("mar") > 0 for f in fr] == [True, False]
    assert len(fr) == 2


def test_semantic_respeta_max_lineas():
    fr = chunking.semantic("\n".join(f"mar {i}" for i in range(10)), lambda ls: np.ones((len(ls), 2)), 0.78, 2, 4)
    assert all(len(f.texto.splitlines()) <= 4 for f in fr)


def test_semantic_umbral_mas_alto_corta_mas_sin_repeticiones():
    def deriva(lineas):  # cada línea gira 0.2 rad respecto a la anterior: texto sin repeticiones
        return np.array([[np.cos(0.2 * i), np.sin(0.2 * i)] for i in range(len(lineas))])
    texto = "\n".join(f"linea distinta {i}" for i in range(16))
    n = {u: len(chunking.semantic(texto, deriva, u, 2, 8)) for u in (0.5, 0.9, 0.99)}
    assert n[0.5] <= n[0.9] <= n[0.99] and n[0.5] < n[0.99]


def test_huella_ignora_mayusculas_y_espacios():
    assert chunking.huella("Hola   Mundo ") == chunking.huella("hola mundo")


def test_metricas_ranking_perfecto_e_inverso():
    rel = {1: 3, 2: 2, 3: 1}
    perfecto = metricas([1, 2, 3, 9, 8], rel, 5)
    assert perfecto["ndcg"] == 1.0 and perfecto["mrr"] == 1.0 and perfecto["recall"] == 1.0
    nada = metricas([7, 8, 9], rel, 3)
    assert nada == {"precision": 0.0, "recall": 0.0, "mrr": 0.0, "ndcg": 0.0}
    assert metricas([9, 1], rel, 2)["mrr"] == 0.5


def test_embeddings_sinteticos_normalizados_y_deterministas():
    t = TextoSintetico()
    a, b = t.embed_texts(["el mar y las olas"]), t.embed_texts(["el mar y las olas"])
    assert a.shape == (1, 384) and abs(np.linalg.norm(a) - 1) < 1e-5 and np.allclose(a, b)
    v = t.embed_texts(["las olas del mar", "la ciudad de noche", "las olas del mar azul"])
    assert float(v[0] @ v[2]) > float(v[0] @ v[1])
    c = ClipSintetico().embed_texts(["portada roja"])
    assert c.shape == (1, 512)


def test_generador_reproducible_y_con_ground_truth(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    ra, rb = corpus.generar("tiny", a, semilla=3), corpus.generar("tiny", b, semilla=3)
    assert {k: v for k, v in ra.items() if k != "destino"} == {k: v for k, v in rb.items() if k != "destino"}
    assert (a / "catalogo" / "cancion.csv").read_text() == (b / "catalogo" / "cancion.csv").read_text()
    assert ra["canciones"] == 48 and ra["preguntas"] == 32
    assert len(list((a / "letras").glob("*.txt"))) == ra["letras"]
    assert len(list((a / "audios").glob("*.wav"))) == ra["audios"]


def test_audio_sintetico_agrupa_por_genero(tmp_path):
    corpus.generar("tiny", tmp_path, semilla=5)
    import csv
    gen = {}
    for r in csv.DictReader(open(tmp_path / "catalogo" / "cancion_genero.csv")):
        gen.setdefault(int(r["id_cancion"]), int(r["id_genero"]))
    aud = list(csv.DictReader(open(tmp_path / "catalogo" / "archivo_audio.csv")))
    E = AudioSintetico().embed_audios([tmp_path / a["ubicacion_archivo"] for a in aud])
    g = np.array([gen[int(a["id_cancion"])] for a in aud])
    S = E @ E.T
    np.fill_diagonal(S, -1)
    assert (g[S.argmax(1)] == g).mean() > 0.4   # el azar con 8 artistas ronda 0.15


def test_router_fechas_e_idiomas():
    from datetime import date
    assert extraer_fechas("entre 1990 y 2000") == (date(1990, 1, 1), date(2000, 12, 31))
    assert extraer_fechas("between 2005 and 1995") == (date(1995, 1, 1), date(2005, 12, 31))
    assert extraer_fechas("después de 2010") == (date(2010, 1, 1), None)
    assert extraer_fechas("antes de 1980") == (None, date(1980, 12, 31))
    assert extraer_fechas("canciones del 2015") == (date(2015, 1, 1), date(2015, 12, 31))
    assert extraer_fechas("sin fechas") == (None, None)
    assert detectar_idioma("canciones en inglés") == "en" and detectar_idioma("em português") == "pt"
    assert detectar_idioma("sobre el mar") is None
