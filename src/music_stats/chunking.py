"""Estrategias de chunking para letras de canciones.

Un 'token' se aproxima como una palabra separada por espacios (mismo criterio del proyecto
original). Cada estrategia devuelve una lista de Fragmento con su rango de tokens.
La deduplicación de coros repetidos se hace con la misma huella que usa la base de datos.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass
class Fragmento:
    numero: int
    texto: str
    token_inicio: int
    token_fin: int


def huella(texto: str) -> str:
    """Igual que fragmento_letra.hash_texto: md5 del texto en minúsculas y espacios colapsados."""
    normalizado = re.sub(r"\s+", " ", texto.strip()).lower()
    return hashlib.md5(normalizado.encode("utf-8")).hexdigest()


def lineas_de(texto: str) -> list[str]:
    return [l.strip() for l in texto.splitlines() if l.strip()]


def _numerar_y_deduplicar(crudos: list[tuple[str, int, int]]) -> list[Fragmento]:
    vistos: set[str] = set()
    salida: list[Fragmento] = []
    for texto, ini, fin in crudos:
        h = huella(texto)
        if h in vistos:      # coro repetido: no se vuelve a guardar
            continue
        vistos.add(h)
        salida.append(Fragmento(len(salida) + 1, texto, ini, fin))
    return salida


def fixed_size(texto: str, chunk_size: int = 64, overlap: int = 16) -> list[Fragmento]:
    if overlap >= chunk_size:
        raise ValueError("overlap debe ser menor que chunk_size")
    tokens = texto.split()
    paso = chunk_size - overlap
    crudos = []
    for ini in range(0, max(len(tokens), 1), paso):
        trozo = tokens[ini: ini + chunk_size]
        if not trozo:
            break
        crudos.append((" ".join(trozo), ini, ini + len(trozo) - 1))
        if ini + chunk_size >= len(tokens):
            break
    return _numerar_y_deduplicar(crudos)


def verse_aware(texto: str, max_lineas: int = 4, overlap_lineas: int = 1) -> list[Fragmento]:
    if overlap_lineas >= max_lineas:
        raise ValueError("overlap_lineas debe ser menor que max_lineas")
    lineas = lineas_de(texto)
    acumulado, pos = [], 0
    for l in lineas:
        n = len(l.split())
        acumulado.append((pos, pos + n - 1))
        pos += n
    paso = max_lineas - overlap_lineas
    crudos = []
    for ini in range(0, len(lineas), paso):
        grupo = lineas[ini: ini + max_lineas]
        if not grupo:
            break
        crudos.append(("\n".join(grupo), acumulado[ini][0], acumulado[ini + len(grupo) - 1][1]))
        if ini + max_lineas >= len(lineas):
            break
    return _numerar_y_deduplicar(crudos)


def semantic(
    texto: str,
    embed_fn: Callable[[Sequence[str]], np.ndarray],
    umbral: float = 0.78,
    min_lineas: int = 2,
    max_lineas: int = 8,
) -> list[Fragmento]:
    """Agrupa líneas consecutivas mientras la similitud coseno entre el centroide del grupo
    y la línea siguiente sea >= umbral. Corta si baja del umbral (y el grupo ya tiene
    min_lineas) o si el grupo llega a max_lineas."""
    lineas = lineas_de(texto)
    if not lineas:
        return []
    vecs = np.asarray(embed_fn(lineas), dtype=np.float32)
    vecs = vecs / np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9, None)
    grupos: list[list[int]] = [[0]]
    for i in range(1, len(lineas)):
        actual = grupos[-1]
        centroide = vecs[actual].mean(axis=0)
        centroide /= max(np.linalg.norm(centroide), 1e-9)
        sim = float(centroide @ vecs[i])
        if len(actual) >= max_lineas or (sim < umbral and len(actual) >= min_lineas):
            grupos.append([i])
        else:
            actual.append(i)
    pos, rangos = 0, []
    for l in lineas:
        n = len(l.split())
        rangos.append((pos, pos + n - 1))
        pos += n
    crudos = [("\n".join(lineas[g[0]: g[-1] + 1]), rangos[g[0]][0], rangos[g[-1]][1]) for g in grupos]
    return _numerar_y_deduplicar(crudos)


def fragmentar(nombre: str, texto: str, parametros: dict, embed_fn=None) -> list[Fragmento]:
    """Despacha según el nombre de la estrategia registrada en estrategia_chunking."""
    if nombre == "fixed_size":
        return fixed_size(texto, int(parametros.get("chunk_size_tokens", 64)), int(parametros.get("overlap_tokens", 16)))
    if nombre == "verse_aware":
        return verse_aware(texto, int(parametros.get("max_lineas", 4)), int(parametros.get("overlap_lineas", 1)))
    if nombre == "semantic":
        if embed_fn is None:
            raise ValueError("La estrategia 'semantic' necesita una función de embeddings de texto")
        return semantic(
            texto, embed_fn, float(parametros.get("umbral_coseno", 0.78)),
            int(parametros.get("min_lineas", 2)), int(parametros.get("max_lineas", 8)),
        )
    raise ValueError(f"Estrategia desconocida: {nombre}")
