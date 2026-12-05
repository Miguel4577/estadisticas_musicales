"""RF-08 · Recomendación personalizada (calculada por fn_recomendar_canciones, sin tabla propia)."""
from __future__ import annotations

from .db import consultar


def recomendar(conn, id_usuario: int, k: int = 10) -> list[dict]:
    filas = consultar(conn, "SELECT * FROM fn_recomendar_canciones(%s, %s)", (id_usuario, k))
    return [dict(id_cancion=f[0], titulo=f[1], artistas=f[2], puntaje=round(f[3], 4), motivo=f[4]) for f in filas]
