"""Generación de embeddings para texto, imágenes y audio.

Dos backends con la misma interfaz:
  · 'real'      → MiniLM multilingüe (texto, 384) · CLIP ViT-B/32 (imagen y texto→imagen, 512) · CLAP (audio, 512).
  · 'sintetico' → vectores deterministas y reproducibles, sin descargar modelos. Sirven para probar la
                  lógica SQL/Python de punta a punta; NO miden la calidad semántica de los modelos reales.

Todos los vectores salen normalizados (norma L2 = 1); la similitud se calcula con coseno (<=>).
"""
from __future__ import annotations

import re
import unicodedata
import wave
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

# Nombres que deben coincidir con las filas sembradas en db/init/06_semillas.sql
MODELOS = {
    "real": {
        "texto": ("paraphrase-multilingual-MiniLM-L12-v2", "1", 384),
        "clip": ("openai/clip-vit-base-patch32", "1", 512),
        "audio": ("laion/clap-htsat-unfused", "1", 512),
    },
    "sintetico": {
        "texto": ("sintetico-hash-texto-384", "1", 384),
        "clip": ("sintetico-clip-512", "1", 512),
        "audio": ("sintetico-audio-512", "1", 512),
    },
}


def normalizar(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    if m.ndim == 1:
        return m / max(float(np.linalg.norm(m)), 1e-9)
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)


def _salida_a_numpy(salida) -> np.ndarray:
    vector = getattr(salida, "pooler_output", salida)
    return normalizar(vector.detach().cpu().numpy())


def _sin_acentos(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")


def _tokens(t: str) -> list[str]:
    return re.findall(r"[a-z0-9ñ]+", _sin_acentos(t))


def _proyeccion(n_entrada: int, dim: int, semilla: int) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    return rng.standard_normal((n_entrada, dim)).astype(np.float32) / np.sqrt(dim)


@dataclass
class Info:
    nombre: str
    version: str
    dim: int


# ======================================================================
# BACKEND SINTÉTICO
# ======================================================================
PALABRAS_VACIAS = set("""el la los las un una unos unas de del al y e o u en con sin por para que se su sus tu tus mi mis me te
the a an of and or to in on with without for my your it is are was be me you i
o a os as um uma de do da dos das no na nos nas e ou em com sem por para que se seu sua teu tua meu minha
le la les un une des du de et ou en dans avec sans pour que se son sa ses ton ta tes mon ma mes je tu il""".split())


class TextoSintetico:
    """Bolsa de palabras (y bigramas) hasheada a 384 dimensiones: textos con palabras en común quedan cercanos."""

    def __init__(self):
        self.info = Info(*MODELOS["sintetico"]["texto"])

    def embed_texts(self, textos: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(textos), self.info.dim), dtype=np.float32)
        for i, t in enumerate(textos):
            toks = [w for w in _tokens(t) if w not in PALABRAS_VACIAS] or _tokens(t)
            for j, w in enumerate(toks):
                h = zlib.crc32(w.encode())
                out[i, h % self.info.dim] += 1.0 if (h >> 16) & 1 else -1.0
                if j + 1 < len(toks):
                    b = zlib.crc32((w + "_" + toks[j + 1]).encode())
                    out[i, b % self.info.dim] += 0.5 if (b >> 16) & 1 else -0.5
        return normalizar(out)


# Palabras de color (es/en/pt/fr) → RGB, para que "portada roja" encuentre portadas rojas
COLORES = {
    "rojo": (200, 40, 40), "red": (200, 40, 40), "vermelho": (200, 40, 40), "rouge": (200, 40, 40),
    "azul": (40, 70, 200), "blue": (40, 70, 200), "bleu": (40, 70, 200),
    "verde": (40, 160, 70), "green": (40, 160, 70), "vert": (40, 160, 70),
    "amarillo": (230, 200, 40), "yellow": (230, 200, 40), "amarelo": (230, 200, 40), "jaune": (230, 200, 40),
    "naranja": (240, 130, 30), "orange": (240, 130, 30), "laranja": (240, 130, 30),
    "morado": (130, 50, 170), "violeta": (130, 50, 170), "purple": (130, 50, 170), "violet": (130, 50, 170),
    "negro": (20, 20, 25), "black": (20, 20, 25), "preto": (20, 20, 25), "noir": (20, 20, 25),
    "blanco": (240, 240, 240), "white": (240, 240, 240), "branco": (240, 240, 240), "blanc": (240, 240, 240),
    "rosa": (235, 120, 170), "pink": (235, 120, 170),
    # femenino y plural
    "roja": (200, 40, 40), "rojos": (200, 40, 40), "rojas": (200, 40, 40), "azules": (40, 70, 200),
    "verdes": (40, 160, 70), "amarilla": (230, 200, 40), "amarillos": (230, 200, 40), "amarillas": (230, 200, 40),
    "naranjas": (240, 130, 30), "morada": (130, 50, 170), "morados": (130, 50, 170), "moradas": (130, 50, 170),
    "negra": (20, 20, 25), "negros": (20, 20, 25), "negras": (20, 20, 25),
    "blanca": (240, 240, 240), "blancos": (240, 240, 240), "blancas": (240, 240, 240), "rosas": (235, 120, 170),
    "vermelha": (200, 40, 40), "amarela": (230, 200, 40), "preta": (20, 20, 25), "branca": (240, 240, 240),
    "rouge": (200, 40, 40), "verte": (40, 160, 70), "jaune": (230, 200, 40), "noire": (20, 20, 25), "blanche": (240, 240, 240),
}


def _features_color(rgb_pixels: np.ndarray) -> np.ndarray:
    """rgb_pixels: (N,3) uint8 → histograma 4x4x4 + color medio. Misma función para imágenes y consultas de color."""
    q = (rgb_pixels // 64).astype(int)
    idx = q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2]
    hist = np.bincount(idx, minlength=64).astype(np.float32)
    hist /= max(hist.sum(), 1.0)
    media = rgb_pixels.mean(axis=0).astype(np.float32) / 255.0
    return np.concatenate([hist * 4.0, media])


class ClipSintetico:
    """Imagen: histograma de color proyectado a 512. Texto: si menciona colores usa su color; si no, hashing."""

    def __init__(self):
        self.info = Info(*MODELOS["sintetico"]["clip"])
        self._proj = _proyeccion(67, self.info.dim, semilla=11)
        self._texto = TextoSintetico()
        self._texto.info = Info("x", "1", self.info.dim)

    def embed_images(self, rutas: Sequence[str | Path]) -> np.ndarray:
        from PIL import Image

        filas = []
        for r in rutas:
            with Image.open(r) as im:
                px = np.asarray(im.convert("RGB").resize((32, 32))).reshape(-1, 3)
            filas.append(_features_color(px))
        return normalizar(np.asarray(filas) @ self._proj)

    def embed_texts(self, textos: Sequence[str]) -> np.ndarray:
        filas = []
        for t in textos:
            cols = [COLORES[w] for w in _tokens(t) if w in COLORES]
            if cols:
                f = np.mean([_features_color(np.tile(np.array(c, dtype=np.uint8), (64, 1))) for c in cols], axis=0)
                filas.append(f @ self._proj)
            else:
                filas.append(self._texto.embed_texts([t])[0])
        return normalizar(np.asarray(filas))


class AudioSintetico:
    """Características espectrales (bandas, centroide, RMS, cruces por cero, ritmo) proyectadas a 512."""

    BANDAS = 48

    def __init__(self):
        self.info = Info(*MODELOS["sintetico"]["audio"])
        self._proj = _proyeccion(self.BANDAS + 4, self.info.dim, semilla=23)

    @staticmethod
    def leer_wav(ruta) -> tuple[np.ndarray, int]:
        with wave.open(str(ruta), "rb") as w:
            sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
            datos = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            datos = datos.reshape(-1, ch).mean(axis=1)
        return datos, sr

    def _features(self, y: np.ndarray, sr: int) -> np.ndarray:
        espectro = np.abs(np.fft.rfft(y * np.hanning(len(y))))
        trozos = np.array_split(espectro[1:], self.BANDAS)
        bandas = np.log1p(np.array([t.mean() * 50 for t in trozos]))
        bandas = (bandas - bandas.mean()) * 2.0   # solo la forma del espectro, no el nivel global
        freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
        centroide = float((freqs * espectro).sum() / max(espectro.sum(), 1e-9)) / (sr / 2)
        rms = float(np.sqrt((y ** 2).mean()))
        zcr = float((np.diff(np.sign(y)) != 0).mean())
        hop = max(sr // 50, 1)
        env = np.array([abs(y[i:i + hop]).mean() for i in range(0, len(y) - hop, hop)])
        env = env - env.mean()
        ac = np.correlate(env, env, "full")[len(env) - 1:]
        ritmo = float(np.argmax(ac[5:40]) + 5) / 40.0 if len(ac) > 40 else 0.0
        return np.concatenate([bandas, [centroide * 4, rms * 4, zcr * 4, ritmo * 2]]).astype(np.float32)

    def embed_audios(self, rutas: Sequence[str | Path]) -> np.ndarray:
        filas = []
        for r in rutas:
            y, sr = self.leer_wav(r)
            filas.append(self._features(y, sr))
        return normalizar(np.asarray(filas) @ self._proj)


# ======================================================================
# BACKEND REAL (importaciones perezosas: solo se cargan si se usan)
# ======================================================================
class TextoMiniLM:
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        n, v, d = MODELOS["real"]["texto"]
        self.info = Info(n, v, d)
        self._m = SentenceTransformer(n)

    def embed_texts(self, textos: Sequence[str]) -> np.ndarray:
        return normalizar(self._m.encode(list(textos), batch_size=64, convert_to_numpy=True,
                                         normalize_embeddings=True, show_progress_bar=False))


class ClipReal:
    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        n, v, d = MODELOS["real"]["clip"]
        self.info = Info(n, v, d)
        self._torch = torch
        self._m = CLIPModel.from_pretrained(n).eval()
        self._p = CLIPProcessor.from_pretrained(n)

    def embed_texts(self, textos: Sequence[str]) -> np.ndarray:
        with self._torch.no_grad():
            inp = self._p(text=list(textos), return_tensors="pt", padding=True, truncation=True)
            return _salida_a_numpy(self._m.get_text_features(**inp))

    def embed_images(self, rutas: Sequence[str | Path]) -> np.ndarray:
        from PIL import Image

        imgs = [Image.open(r).convert("RGB") for r in rutas]
        with self._torch.no_grad():
            inp = self._p(images=imgs, return_tensors="pt")
            return _salida_a_numpy(self._m.get_image_features(**inp))


class AudioClap:
    SR = 48000

    def __init__(self):
        import torch
        from transformers import ClapModel, ClapProcessor

        n, v, d = MODELOS["real"]["audio"]
        self.info = Info(n, v, d)
        self._torch = torch
        self._m = ClapModel.from_pretrained(n).eval()
        self._p = ClapProcessor.from_pretrained(n)

    def embed_audios(self, rutas: Sequence[str | Path]) -> np.ndarray:
        import librosa

        ondas = [librosa.load(str(r), sr=self.SR, mono=True)[0] for r in rutas]
        with self._torch.no_grad():
            try:
                inp = self._p(audio=ondas, sampling_rate=self.SR, return_tensors="pt", padding=True)
            except TypeError:  # versiones antiguas usan el argumento "audios"
                inp = self._p(audios=ondas, sampling_rate=self.SR, return_tensors="pt", padding=True)
            return _salida_a_numpy(self._m.get_audio_features(**inp))


class Embedders:
    """Agrupa los tres espacios de embeddings de un backend."""

    def __init__(self, backend: str, texto, clip, audio):
        self.backend, self.texto, self.clip, self.audio = backend, texto, clip, audio


def crear_embedders(backend: str = "real", cargar: Sequence[str] = ("texto", "clip", "audio")) -> Embedders:
    """cargar permite no cargar modelos pesados que no se vayan a usar (p. ej. solo 'texto')."""
    if backend not in MODELOS:
        raise ValueError("backend debe ser 'real' o 'sintetico'")
    fabricas = {
        "sintetico": {"texto": TextoSintetico, "clip": ClipSintetico, "audio": AudioSintetico},
        "real": {"texto": TextoMiniLM, "clip": ClipReal, "audio": AudioClap},
    }[backend]
    return Embedders(backend, *[fabricas[m]() if m in cargar else None for m in ("texto", "clip", "audio")])


def id_modelo(conn, info: Info) -> int:
    """Devuelve el id registrado en modelo_embedding para este modelo; falla si no está sembrado."""
    with conn.cursor() as cur:
        cur.execute("SELECT id_modelo FROM modelo_embedding WHERE nombre=%s AND version=%s", (info.nombre, info.version))
        fila = cur.fetchone()
    if not fila:
        raise RuntimeError(f"El modelo {info.nombre} v{info.version} no está en modelo_embedding (¿se ejecutó init-db?)")
    return fila[0]
