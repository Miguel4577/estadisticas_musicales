"""Interfaz de línea de comandos:  python -m music_stats.cli <comando> [opciones]"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from . import asistente, busqueda, corpus, db, evaluacion, ingesta, recomendar as rec, router
from .config import cargar_config
from .embeddings import crear_embedders


def _tabla(filas: list[dict]) -> None:
    if not filas:
        print("(sin filas)")
        return
    cols = list(filas[0])
    ancho = {c: max(len(str(c)), *(len(str(f[c])) for f in filas)) for c in cols}
    print("  ".join(str(c).ljust(ancho[c]) for c in cols))
    for f in filas:
        print("  ".join(str(f[c]).ljust(ancho[c]) for c in cols))


def _fecha(s: str | None):
    return datetime.fromisoformat(s) if s else None


def _imprimir_resultados(res: dict) -> None:
    print(f"consulta #{res['id_consulta']} · recuperación {res['tipo']}")
    for r in res["resultados"]:
        sim = "" if r.similitud is None else f" [{r.similitud:.3f}]"
        texto = (r.texto or "").replace("\n", " / ")[:90]
        print(f"  {r.posicion}. {r.titulo or '(sin título)'}{sim} — {r.artistas or ''} {('· ' + texto) if texto else ''}")


def main(argv: list[str] | None = None) -> int:
    cfg = cargar_config()
    ap = argparse.ArgumentParser(prog="music_stats", description="Music Statistics · buscador musical híbrido")
    ap.add_argument("--backend", choices=["real", "sintetico"], default=cfg.embedding_backend,
                    help="real = MiniLM/CLIP/CLAP · sintetico = vectores deterministas (pruebas)")
    ap.add_argument("--perfil", choices=list(corpus.PERFILES), default="medio")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init-db", help="crea el esquema (usa --reset para borrarlo antes)")
    p.add_argument("--reset", action="store_true")
    p = sub.add_parser("generate", help="genera el corpus sintético del perfil")
    p.add_argument("--semilla", type=int, default=42)
    p = sub.add_parser("ingest", help="carga catálogo y letras, fragmenta y calcula embeddings")
    p.add_argument("--solo-relacional", action="store_true")
    sub.add_parser("embed", help="calcula solo los embeddings que faltan")
    p = sub.add_parser("search", help="búsqueda semántica en letras (RF-02/RF-04)")
    p.add_argument("texto"); p.add_argument("--k", type=int, default=5)
    p.add_argument("--estrategia", default="verse_aware"); p.add_argument("--idioma")
    p.add_argument("--genero"); p.add_argument("--sin-genero", action="store_true"); p.add_argument("--artista", type=int)
    p = sub.add_parser("covers", help="portadas por descripción (RF-03)")
    p.add_argument("texto"); p.add_argument("--k", type=int, default=5)
    p = sub.add_parser("audio", help="canciones con audio similar a un archivo (RF-07)")
    p.add_argument("ruta"); p.add_argument("--k", type=int, default=5)
    p = sub.add_parser("lang-dates", help="canciones por idioma y fechas (RF-01)")
    p.add_argument("idioma"); p.add_argument("--desde"); p.add_argument("--hasta"); p.add_argument("--limite", type=int, default=20)
    p = sub.add_parser("ask", help="router + búsqueda + respuesta RAG")
    p.add_argument("texto"); p.add_argument("--archivo"); p.add_argument("--usuario", type=int); p.add_argument("--k", type=int, default=5)
    p = sub.add_parser("agent", help="agente ReAct con Gemini (requiere GEMINI_API_KEY)")
    p.add_argument("texto")
    p = sub.add_parser("recommend", help="recomendaciones para un usuario (RF-08)")
    p.add_argument("usuario", type=int); p.add_argument("--k", type=int, default=10)
    p = sub.add_parser("stats", help="estadísticas musicales")
    p.add_argument("tipo", choices=["canciones", "artistas", "generos"]); p.add_argument("--desde"); p.add_argument("--hasta")
    p.add_argument("--limite", type=int, default=10)
    p = sub.add_parser("rag-metrics", help="métricas de calidad del RAG (RF-06)")
    p.add_argument("--desde"); p.add_argument("--hasta")
    p = sub.add_parser("evaluate", help="evalúa la recuperación con las preguntas de evaluación")
    p.add_argument("--k", type=int, default=5); p.add_argument("--estrategia", help="una sola; por defecto, todas")
    p = sub.add_parser("experiment", help="experimento de chunking con barrido del umbral semántico")
    p.add_argument("--umbrales", default="0.70,0.74,0.78,0.82,0.85"); p.add_argument("--k", type=int, default=5)
    p.add_argument("--limite", type=int); p.add_argument("--salida")
    a = ap.parse_args(argv)

    base = cfg.corpus_dir(a.perfil)
    if a.cmd == "generate":
        print(json.dumps(corpus.generar(a.perfil, base, a.semilla), ensure_ascii=False, indent=2))
        return 0

    conn = db.conectar(cfg)
    if a.cmd == "init-db":
        print("Ejecutado:", ", ".join(db.inicializar_bd(conn, cfg, a.reset)))
        return 0

    necesita = {"ingest": ("texto", "clip", "audio"), "embed": ("texto", "clip", "audio"), "covers": ("clip",),
                "audio": ("audio",), "ask": ("texto", "clip", "audio"), "agent": ("texto", "clip", "audio"),
                "search": ("texto",), "evaluate": ("texto",), "experiment": ("texto",)}.get(a.cmd)
    emb = crear_embedders(a.backend, necesita) if necesita else None

    if a.cmd == "ingest":
        print(json.dumps(ingesta.ingestar(conn, base, emb, a.solo_relacional), ensure_ascii=False, indent=2, default=str))
    elif a.cmd == "embed":
        print(ingesta.vectorizar_todo(conn, emb, base))
    elif a.cmd == "search":
        id_g = None
        if a.genero:
            id_g = router.cargar_catalogos(conn)["generos"].get(router.normalizar(a.genero))
            if id_g is None:
                print(f"Género desconocido: {a.genero}"); return 1
        _imprimir_resultados(busqueda.buscar_letras(conn, emb, a.texto, a.k, a.estrategia, a.idioma, id_g, a.artista, a.sin_genero))
    elif a.cmd == "covers":
        _imprimir_resultados(busqueda.buscar_portadas(conn, emb, a.texto, a.k))
    elif a.cmd == "audio":
        _imprimir_resultados(busqueda.buscar_audio_similar(conn, emb, a.ruta, a.k))
    elif a.cmd == "lang-dates":
        d = _fecha(a.desde); h = _fecha(a.hasta)
        _imprimir_resultados(busqueda.canciones_por_idioma_y_fechas(conn, a.idioma, d.date() if d else None, h.date() if h else None, a.limite))
    elif a.cmd == "ask":
        r = asistente.preguntar(conn, emb, a.texto, a.archivo, a.k, id_usuario=a.usuario, cfg=cfg)
        print(f"ruta elegida: {r['ruta'].tipo} {r['ruta'].params or ''}")
        for n in r["ruta"].notas:
            print("nota:", n)
        print(r["respuesta"]["texto"])
    elif a.cmd == "agent":
        from . import agente
        print(agente.preguntar_al_agente(agente.crear_agente(conn, emb, cfg), a.texto))
    elif a.cmd == "recommend":
        _tabla(rec.recomendar(conn, a.usuario, a.k))
    elif a.cmd == "stats":
        fn = {"canciones": "fn_top_canciones(%s, %s, %s)", "artistas": "fn_top_artistas(%s, %s, %s)", "generos": "fn_estadisticas_genero(%s, %s)"}[a.tipo]
        params = (_fecha(a.desde), _fecha(a.hasta)) + ((a.limite,) if a.tipo != "generos" else ())
        with conn.cursor() as cur:
            cur.execute(f"SELECT * FROM {fn}", params)
            cols = [c.name for c in cur.description]
            _tabla([dict(zip(cols, f)) for f in cur.fetchall()])
    elif a.cmd == "rag-metrics":
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM fn_metricas_rag(%s, %s)", (_fecha(a.desde), _fecha(a.hasta)))
            cols = [c.name for c in cur.description]
            _tabla([dict(zip(cols, f)) for f in cur.fetchall()])
    elif a.cmd == "evaluate":
        if a.estrategia:
            _tabla([evaluacion.evaluar_estrategia(conn, emb, a.estrategia, a.k)])
        else:
            _tabla(evaluacion.comparar_estrategias(conn, emb, a.k, con_respuesta=True))
    elif a.cmd == "experiment":
        umbrales = [float(x) for x in a.umbrales.split(",")]
        salida = Path(a.salida) if a.salida else cfg.data_dir / "experimento_chunking.csv"
        _tabla(evaluacion.experimento_chunking(conn, emb, umbrales, a.k, a.limite, salida))
        print(f"\nCSV guardado en {salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
