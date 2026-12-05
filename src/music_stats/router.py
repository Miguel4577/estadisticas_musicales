"""Router de reglas (se ejecuta antes del agente, como en el proyecto original).

Decide qué búsqueda usar a partir del texto y de si se adjuntó un archivo:
  · archivo de audio                   → audio similar (RF-07)
  · archivo de imagen                  → portadas parecidas (RF-03)
  · menciona portada/cover             → portadas por texto (RF-03)
  · idioma + rango de fechas           → SQL clásico (RF-01)
  · cualquier otra cosa                → letras (RF-02), con filtros de idioma/género/artista (RF-04)
Extrae también exclusiones ("sin rock", "no jazz", "without salsa").
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .db import consultar

EXT_AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
EXT_IMAGEN = {".png", ".jpg", ".jpeg", ".webp"}
PALABRAS_PORTADA = {"portada", "portadas", "cover", "covers", "caratula", "caratulas", "artwork", "pochette", "capa", "capas"}
IDIOMAS = {"espanol": "es", "castellano": "es", "spanish": "es", "ingles": "en", "english": "en",
           "portugues": "pt", "portuguese": "pt", "frances": "fr", "french": "fr", "francais": "fr"}
NEGACIONES = ("sin", "no", "without", "excluye", "excluir", "excepto", "menos", "sem", "pas")


def normalizar(t: str) -> str:
    t = unicodedata.normalize("NFD", t.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


@dataclass
class Ruta:
    tipo: str                    # 'audio' | 'imagen' | 'portadas' | 'idioma_fechas' | 'letras'
    texto: str
    params: dict = field(default_factory=dict)
    notas: list[str] = field(default_factory=list)


def extraer_fechas(t: str) -> tuple[date | None, date | None]:
    """Interpreta rangos de años o fechas ISO. Devuelve (desde, hasta); None = sin límite."""
    n = normalizar(t)
    iso = re.findall(r"\b(\d{4})-(\d{2})-(\d{2})\b", n)
    if len(iso) >= 2:
        a, b = (date(int(y), int(m), int(d)) for y, m, d in iso[:2])
        return min(a, b), max(a, b)
    m = re.search(r"\b(?:entre|between|de|from|del)\s+(?:el\s+)?(\d{4})\s+(?:y|and|a|to|al|e|et)\s+(?:el\s+)?(\d{4})\b", n)
    if m:
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        return date(a, 1, 1), date(b, 12, 31)
    m = re.search(r"\b(?:despues de|after|desde|since|depois de|apres)\s+(?:el\s+)?(\d{4})\b", n)
    if m:
        return date(int(m.group(1)), 1, 1), None
    m = re.search(r"\b(?:antes de|before|hasta|until|ate|avant)\s+(?:el\s+)?(\d{4})\b", n)
    if m:
        return None, date(int(m.group(1)), 12, 31)
    m = re.search(r"\b(?:en|in|del|de|durante|em)\s+(?:el\s+)?(?:ano\s+)?((?:19|20)\d{2})\b", n)
    if m:
        y = int(m.group(1))
        return date(y, 1, 1), date(y, 12, 31)
    return None, None


def detectar_idioma(t: str) -> str | None:
    for palabra in re.findall(r"[a-z]+", normalizar(t)):
        if palabra in IDIOMAS:
            return IDIOMAS[palabra]
    return None


def _precede_negacion(n: str, inicio: int) -> bool:
    previas = re.findall(r"[a-z]+", n[max(0, inicio - 25):inicio])[-2:]
    return any(p in NEGACIONES for p in previas)


def _buscar_entidad(n: str, nombres: dict[str, int]) -> tuple[int | None, bool]:
    """Busca el nombre más largo mencionado; devuelve (id, negado)."""
    mejor = None
    for nombre, id_ in nombres.items():
        if not nombre:
            continue
        m = re.search(rf"\b{re.escape(nombre)}\b", n)
        if m and (mejor is None or len(nombre) > len(mejor[0])):
            mejor = (nombre, id_, m.start())
    if not mejor:
        return None, False
    return mejor[1], _precede_negacion(n, mejor[2])


def cargar_catalogos(conn) -> dict[str, dict[str, int]]:
    generos = {normalizar(n): i for i, n in consultar(conn, "SELECT id_genero, nombre FROM genero")}
    artistas = {re.sub(r"\s*#\d+$", "", normalizar(n)).strip(): i
                for i, n in consultar(conn, "SELECT id_artista, nombre_artistico FROM artista")}
    return {"generos": generos, "artistas": artistas}


def enrutar(conn, texto: str, ruta_archivo: str | Path | None = None, catalogos: dict | None = None) -> Ruta:
    if ruta_archivo:
        ext = Path(ruta_archivo).suffix.lower()
        if ext in EXT_AUDIO:
            return Ruta("audio", texto, {"ruta": str(ruta_archivo)})
        if ext in EXT_IMAGEN:
            return Ruta("imagen", texto, {"ruta": str(ruta_archivo)})
    n = normalizar(texto)
    palabras = set(re.findall(r"[a-z]+", n))
    if palabras & PALABRAS_PORTADA:
        return Ruta("portadas", texto)
    iso = detectar_idioma(texto)
    desde, hasta = extraer_fechas(texto)
    if iso and (desde or hasta):
        return Ruta("idioma_fechas", texto, {"codigo_iso": iso, "desde": desde, "hasta": hasta})
    cat = catalogos or cargar_catalogos(conn)
    params: dict = {}
    notas: list[str] = []
    if iso:
        params["codigo_iso"] = iso
    id_g, neg_g = _buscar_entidad(n, cat["generos"])
    if id_g:
        params["id_genero"], params["excluir_genero"] = id_g, neg_g
    id_a, neg_a = _buscar_entidad(n, cat["artistas"])
    if id_a:
        if neg_a:
            notas.append("La exclusión de artistas no está soportada; se ignoró el filtro de artista.")
        else:
            params["id_artista"] = id_a
    if (desde or hasta) and not iso:
        notas.append("Se detectaron fechas pero no un idioma; el filtro por fechas solo aplica junto a un idioma (RF-01).")
    return Ruta("letras", texto, params, notas)
