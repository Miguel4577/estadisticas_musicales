"""Generador de corpus SINTÉTICO (sin derechos de autor).

Produce, bajo data/corpus/<perfil>/:
  catalogo/*.csv      catálogo, usuarios, preferencias, listas, interacciones y preguntas de evaluación
  letras/*.txt        una letra por archivo, con cabecera de metadatos (mismo patrón que los .txt del proyecto original)
  portadas/*.png      portadas generadas con PIL (color dominante conocido)
  audios/*.wav        clips generados con numpy (timbre/tempo según el género)

Todo es reproducible con la misma semilla. Cada canción tiene un tema principal conocido, de modo que
las preguntas de evaluación tienen ground truth exacto.
"""
from __future__ import annotations

import csv
import math
import random
import wave
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

PERFILES = {
    "tiny":   dict(artistas=8,   canciones=48,   usuarios=12,   inter_por_usuario=25),
    "medio":  dict(artistas=60,  canciones=600,  usuarios=300,  inter_por_usuario=60),
    "grande": dict(artistas=300, canciones=3000, usuarios=2000, inter_por_usuario=80),
}

IDIOMAS = [("Español", "es"), ("Inglés", "en"), ("Portugués", "pt"), ("Francés", "fr")]

PAISES = [("Colombia", "es"), ("México", "es"), ("España", "es"), ("Argentina", "es"),
          ("Estados Unidos", "en"), ("Reino Unido", "en"), ("Brasil", "pt"), ("Portugal", "pt"),
          ("Francia", "fr"), ("Canadá", "fr")]

# nombre, hz base, bpm, forma de onda, ruido, paleta (color dominante de portada, color de acento)
GENEROS = [
    ("Rock", 110, 140, "square", 0.05, ("rojo", "negro")),
    ("Pop", 220, 120, "sine", 0.01, ("rosa", "amarillo")),
    ("Salsa", 196, 180, "saw", 0.02, ("naranja", "rojo")),
    ("Reggaetón", 98, 95, "sine", 0.01, ("morado", "negro")),
    ("Jazz", 175, 100, "triangle", 0.01, ("azul", "negro")),
    ("Folk", 147, 90, "sine", 0.02, ("verde", "amarillo")),
    ("Electrónica", 262, 128, "square", 0.00, ("azul", "morado")),
    ("Hip hop", 82, 90, "saw", 0.03, ("negro", "naranja")),
    ("Balada", 196, 70, "sine", 0.005, ("rosa", "blanco")),
    ("Cumbia", 165, 100, "saw", 0.02, ("verde", "naranja")),
    ("Clásica", 262, 60, "triangle", 0.0, ("blanco", "azul")),
]

TEMAS = {
    "Amor": "Canciones sobre el enamoramiento y el afecto.",
    "Desamor": "Canciones sobre la ruptura, la ausencia y el adiós.",
    "Mar": "Canciones sobre el mar, la playa y la navegación.",
    "Ciudad": "Canciones sobre la vida urbana y la noche en la ciudad.",
    "Fiesta": "Canciones sobre el baile, los amigos y la celebración.",
    "Nostalgia": "Canciones sobre la infancia y el pasado.",
    "Libertad": "Canciones sobre el camino, el viento y la libertad.",
    "Lluvia": "Canciones sobre la lluvia y la tormenta.",
}

# 8 sintagmas nominales (con artículo incluido) por tema e idioma
LEX = {
 "es": {
  "Amor": ["el amor", "tus besos", "tu mirada", "el abrazo", "tu sonrisa", "el corazón", "tus manos", "la ternura"],
  "Desamor": ["el olvido", "tu ausencia", "las lágrimas", "el adiós", "la herida", "el vacío", "tu recuerdo", "la soledad"],
  "Mar": ["el mar", "las olas", "la playa", "la arena", "el faro", "la marea", "el barco", "las gaviotas"],
  "Ciudad": ["la ciudad", "las luces", "el asfalto", "los edificios", "el metro", "la avenida", "los semáforos", "la multitud"],
  "Fiesta": ["la fiesta", "el baile", "la música", "los tambores", "la pista", "el ritmo", "los amigos", "la madrugada"],
  "Nostalgia": ["la infancia", "las fotos viejas", "el pueblo", "la vieja casa", "los años idos", "el ayer", "la abuela", "el tiempo"],
  "Libertad": ["la libertad", "el viento", "las alas", "el horizonte", "el camino", "el cielo abierto", "las montañas", "la carretera"],
  "Lluvia": ["la lluvia", "las gotas", "el trueno", "las nubes", "el paraguas", "los charcos", "la tormenta", "la ventana mojada"],
 },
 "en": {
  "Amor": ["love", "your kisses", "your eyes", "the embrace", "your smile", "my heart", "your hands", "the tenderness"],
  "Desamor": ["the goodbye", "your absence", "the tears", "the wound", "the emptiness", "your memory", "the loneliness", "the broken promise"],
  "Mar": ["the sea", "the waves", "the beach", "the sand", "the lighthouse", "the tide", "the ship", "the seagulls"],
  "Ciudad": ["the city", "the lights", "the asphalt", "the buildings", "the subway", "the avenue", "the traffic lights", "the crowd"],
  "Fiesta": ["the party", "the dance", "the music", "the drums", "the dance floor", "the rhythm", "my friends", "the dawn"],
  "Nostalgia": ["my childhood", "the old photos", "the hometown", "the old house", "the years gone by", "yesterday", "my grandmother", "time"],
  "Libertad": ["freedom", "the wind", "the wings", "the horizon", "the road", "the open sky", "the mountains", "the highway"],
  "Lluvia": ["the rain", "the raindrops", "the thunder", "the clouds", "the umbrella", "the puddles", "the storm", "the wet window"],
 },
 "pt": {
  "Amor": ["o amor", "teus beijos", "teu olhar", "o abraço", "teu sorriso", "o coração", "tuas mãos", "a ternura"],
  "Desamor": ["o adeus", "tua ausência", "as lágrimas", "a ferida", "o vazio", "tua lembrança", "a solidão", "a promessa quebrada"],
  "Mar": ["o mar", "as ondas", "a praia", "a areia", "o farol", "a maré", "o barco", "as gaivotas"],
  "Ciudad": ["a cidade", "as luzes", "o asfalto", "os prédios", "o metrô", "a avenida", "os semáforos", "a multidão"],
  "Fiesta": ["a festa", "a dança", "a música", "os tambores", "a pista", "o ritmo", "os amigos", "a madrugada"],
  "Nostalgia": ["a infância", "as fotos antigas", "a vila", "a casa velha", "os anos idos", "o ontem", "a vovó", "o tempo"],
  "Libertad": ["a liberdade", "o vento", "as asas", "o horizonte", "o caminho", "o céu aberto", "as montanhas", "a estrada"],
  "Lluvia": ["a chuva", "as gotas", "o trovão", "as nuvens", "o guarda-chuva", "as poças", "a tempestade", "a janela molhada"],
 },
 "fr": {
  "Amor": ["l'amour", "tes baisers", "ton regard", "l'étreinte", "ton sourire", "le cœur", "tes mains", "la tendresse"],
  "Desamor": ["l'adieu", "ton absence", "les larmes", "la blessure", "le vide", "ton souvenir", "la solitude", "la promesse brisée"],
  "Mar": ["la mer", "les vagues", "la plage", "le sable", "le phare", "la marée", "le bateau", "les mouettes"],
  "Ciudad": ["la ville", "les lumières", "l'asphalte", "les immeubles", "le métro", "l'avenue", "les feux rouges", "la foule"],
  "Fiesta": ["la fête", "la danse", "la musique", "les tambours", "la piste", "le rythme", "les amis", "l'aube"],
  "Nostalgia": ["l'enfance", "les vieilles photos", "le village", "la vieille maison", "les années passées", "l'hier", "la grand-mère", "le temps"],
  "Libertad": ["la liberté", "le vent", "les ailes", "l'horizon", "le chemin", "le ciel ouvert", "les montagnes", "la route"],
  "Lluvia": ["la pluie", "les gouttes", "le tonnerre", "les nuages", "le parapluie", "les flaques", "l'orage", "la fenêtre mouillée"],
 },
}

# Plantillas de línea (se evitan "a/de + sintagma" para no romper contracciones al/del, do/no, du/au)
PLANTILLAS = {
 "es": ["Cuando veo {a} pienso en {b}", "{A} me recuerda tu nombre y {b}", "Hoy te busco entre {a} y {b}",
        "No hay camino sin {a} ni noche sin {b}", "Canto con {a} mientras sueño con {b}",
        "Dime si {a} todavía guarda {b}", "Siempre volveré hacia {a} y hacia {b}",
        "Entre {a} y {b} se me va la vida", "Contigo aprendí a querer {a} y {b}",
        "Y si el mundo se acaba, quiero {a} por última vez", "Solo pido {a} y {b} esta noche",
        "{A} y {b}, eso es todo lo que tengo"],
 "en": ["When I see {a} I think of {b}", "{A} reminds me of your name and {b}", "Tonight I'm looking for you between {a} and {b}",
        "There is no road without {a} and no night without {b}", "I sing with {a} while I dream of {b}",
        "Tell me if {a} still keeps {b}", "I will always come back to {a} and {b}",
        "Between {a} and {b} my life slips away", "You taught me to love {a} and {b}",
        "If the world ends, let it be with {a} one last time", "I only ask for {a} and {b} tonight",
        "{A} and {b}, that's all I have"],
 "pt": ["Hoje procuro você entre {a} e {b}", "Não há caminho sem {a} nem noite sem {b}", "Canto com {a} enquanto sonho com {b}",
        "Me diz se {a} ainda guarda {b}", "Entre {a} e {b} a vida vai embora", "{A} e {b}, é tudo o que eu tenho",
        "Só quero {a} e {b} esta noite", "Contigo aprendi a querer {a} e {b}",
        "Se o mundo acabar, quero {a} uma última vez", "Eu vejo {a} e esqueço {b}",
        "Sempre vou querer {a} com {b}", "Sem {a} não há canção, sem {b} não há razão"],
 "fr": ["Ce soir je te cherche entre {a} et {b}", "Il n'y a pas de chemin sans {a} ni de nuit sans {b}",
        "Je chante avec {a} et je garde {b}", "Dis-moi si {a} garde encore {b}", "Entre {a} et {b} ma vie s'en va",
        "{A} et {b}, c'est tout ce que j'ai", "Je ne veux que {a} et {b} cette nuit",
        "Avec toi j'ai appris à aimer {a} et {b}", "Si le monde s'arrête, je veux {a} une dernière fois",
        "Je vois {a} et j'oublie {b}", "Je reviendrai toujours vers {a} et vers {b}",
        "Sans {a} pas de chanson, sans {b} pas de raison"],
}
PREFIJO_PREGUNTA = {
    "es": "Quiero canciones sobre", "en": "I want songs about",
    "pt": "Quero músicas sobre", "fr": "Je veux des chansons sur",
}
CONJ = {"es": "y", "en": "and", "pt": "e", "fr": "et"}

NOMBRES = ["Ana", "Luis", "Marta", "Pedro", "Sofía", "Diego", "Laura", "Andrés", "Camila", "Jorge", "Valentina",
           "Mateo", "Isabel", "Daniel", "Lucía", "Felipe", "Paula", "Sergio", "Elena", "Tomás"]
APELLIDOS = ["García", "Rojas", "Martínez", "López", "Gómez", "Silva", "Pérez", "Torres", "Ramírez", "Castro",
             "Vargas", "Ortiz", "Herrera", "Mejía", "Duarte", "Navarro"]
SILABAS = ["lu", "na", "ro", "mi", "sol", "ka", "ve", "ta", "do", "ri", "mo", "ba", "lin", "sa", "tor", "quen", "al", "ze"]
ZONAS = ["America/Bogota", "America/Mexico_City", "Europe/Madrid", "America/Argentina/Buenos_Aires",
         "America/New_York", "Europe/London", "America/Sao_Paulo", "Europe/Paris"]


def _cap(t: str) -> str:
    return t[0].upper() + t[1:]


def _linea(rng: random.Random, lang: str, tema: str, secundario: str) -> str:
    plantilla = rng.choice(PLANTILLAS[lang])
    pool_a = LEX[lang][tema]
    pool_b = LEX[lang][secundario] if rng.random() < 0.15 else pool_a
    a, b = rng.sample(pool_a, 2)
    if pool_b is not pool_a:
        b = rng.choice(pool_b)
    return plantilla.format(a=a, b=b, A=_cap(a))


def generar_letra(rng: random.Random, lang: str, tema: str, secundario: str) -> str:
    """Estructura: estrofa · coro · estrofa · coro · puente · coro. El coro se repite igual (para probar dedupe)."""
    verso = lambda n: "\n".join(_linea(rng, lang, tema, secundario) for _ in range(n))
    coro = verso(4)
    return "\n\n".join([verso(4), coro, verso(4), coro, verso(2), coro])


def titulo_cancion(rng: random.Random, lang: str, tema: str) -> str:
    a, b = rng.sample(LEX[lang][tema], 2)
    return _cap(a) if rng.random() < 0.5 else f"{_cap(a)} {CONJ[lang]} {b}"


# ----------------------------------------------------------------------
# Audio y portadas
# ----------------------------------------------------------------------
def _onda(forma: str, fase: np.ndarray) -> np.ndarray:
    if forma == "square":
        return np.sign(np.sin(fase))
    if forma == "saw":
        return 2 * (fase / (2 * np.pi) % 1) - 1
    if forma == "triangle":
        return 2 * np.abs(2 * (fase / (2 * np.pi) % 1) - 1) - 1
    return np.sin(fase)


def escribir_audio(ruta: Path, rng: random.Random, genero: tuple, sr: int = 8000, segundos: float = 4.0) -> float:
    _, hz, bpm, forma, ruido, _ = genero
    n = int(sr * segundos)
    t = np.arange(n) / sr
    escala = np.array([1, 1.125, 1.25, 1.5, 1.667, 2.0])
    base = hz * rng.uniform(0.95, 1.05)
    dur_nota = 60.0 / bpm / 2
    y = np.zeros(n, dtype=np.float32)
    ini = 0.0
    while ini < segundos:
        f = base * rng.choice(list(escala))
        i0, i1 = int(ini * sr), min(int((ini + dur_nota) * sr), n)
        tt = t[i0:i1] - ini
        env = np.exp(-tt * 4.0)
        y[i0:i1] += (_onda(forma, 2 * np.pi * f * tt) * env).astype(np.float32)
        ini += dur_nota
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    y += (nrng.standard_normal(n) * ruido).astype(np.float32)
    y = y / max(float(np.abs(y).max()), 1e-6) * 0.8
    with wave.open(str(ruta), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((y * 32767).astype(np.int16).tobytes())
    return segundos


def escribir_portada(ruta: Path, rng: random.Random, titulo: str, genero: tuple) -> str:
    from PIL import Image, ImageDraw

    from .embeddings import COLORES

    dominante, acento = genero[5]
    base = np.array(COLORES[dominante], dtype=np.float32)
    ac = np.array(COLORES[acento], dtype=np.float32)
    n = 128
    grad = np.linspace(0.85, 1.0, n, dtype=np.float32)[:, None, None]
    img = np.clip(base[None, None, :] * grad + rng.uniform(-12, 12), 0, 255) * np.ones((n, n, 3), dtype=np.float32)
    im = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(rng.randint(2, 4)):  # círculos de acento pequeños: el color dominante sigue siendo el de fondo
        r, cx, cy = rng.randint(6, 14), rng.randint(15, n - 15), rng.randint(15, n - 15)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tuple(int(v) for v in ac))
    d.text((6, n - 16), titulo[:20], fill=(255, 255, 255))
    im.save(ruta)
    return f"Portada de color {dominante} con círculos de color {acento} del álbum {titulo}"


# ----------------------------------------------------------------------
# Generador principal
# ----------------------------------------------------------------------
def _csv(ruta: Path, cabecera: list[str], filas: list[list]) -> None:
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecera)
        w.writerows(filas)


def generar(perfil: str, destino: Path, semilla: int = 42, fecha_base: date | None = None) -> dict:
    if perfil not in PERFILES:
        raise ValueError(f"Perfil desconocido: {perfil} (usa {', '.join(PERFILES)})")
    P = PERFILES[perfil]
    rng = random.Random(semilla)
    fecha_base = fecha_base or date.today()
    cat = destino / "catalogo"
    for sub in ("catalogo", "letras", "portadas", "audios"):
        (destino / sub).mkdir(parents=True, exist_ok=True)

    # --- catálogos fijos
    idiomas = [(i + 1, n, iso) for i, (n, iso) in enumerate(IDIOMAS)]
    iso_a_id = {iso: i for i, _, iso in idiomas}
    paises = [(i + 1, n, l) for i, (n, l) in enumerate(PAISES)]
    sellos = [(i + 1, f"Sello {s.capitalize()}") for i, s in enumerate(["norte", "sur", "este", "oeste", "central", "costa"])]
    generos = [(i + 1, g[0]) for i, g in enumerate(GENEROS)]
    temas = [(i + 1, n, d) for i, (n, d) in enumerate(TEMAS.items())]
    tema_id = {n: i for i, n, _ in temas}

    # --- artistas
    artistas, art_info = [], {}
    for i in range(1, P["artistas"] + 1):
        pais = rng.choice(paises)
        nombre = "".join(rng.choice(SILABAS) for _ in range(rng.randint(2, 3))).capitalize()
        if rng.random() < 0.4:
            nombre += " " + rng.choice(APELLIDOS)
        gen = rng.randrange(len(GENEROS))
        art_info[i] = dict(pais=pais, genero=gen, lang=pais[2])
        artistas.append([i, f"{nombre} #{i}", rng.choice(["solista", "banda", "solista"]), pais[0],
                         date(rng.randint(1965, 2015), 1, 1).isoformat()])

    # --- álbumes y canciones
    n_alb = max(math.ceil(P["canciones"] / 6), P["artistas"])
    albumes, album_imagen, imagenes, canciones, album_cancion = [], [], [], [], []
    cancion_artista, cancion_genero, cancion_tema, audios = [], [], [], []
    letras_meta = []
    song_info: dict[int, dict] = {}
    # Reparte las canciones por álbum de forma pareja: el total es exactamente P["canciones"]
    base_pistas, resto = divmod(P["canciones"], n_alb)
    pistas_por_album = {a: base_pistas + (1 if a <= resto else 0) for a in range(1, n_alb + 1)}
    id_c = id_au = id_l = 0
    for id_alb in range(1, n_alb + 1):
        art = ((id_alb - 1) % P["artistas"]) + 1
        info = art_info[art]
        genero = GENEROS[info["genero"]]
        f_alb = date(rng.randint(1970, fecha_base.year - 1), rng.randint(1, 12), rng.randint(1, 28))
        titulo_alb = f"Álbum {_cap(rng.choice(LEX['es'][rng.choice(list(TEMAS))]))} {id_alb}"
        albumes.append([id_alb, titulo_alb, f_alb.isoformat(), rng.choice(["album", "ep", "single"]), rng.choice(sellos)[0]])
        ruta_img = f"portadas/{id_alb}.png"
        desc = escribir_portada(destino / ruta_img, rng, titulo_alb, genero)
        imagenes.append([id_alb, ruta_img, desc, f"Portada de {titulo_alb}", "generador sintetico", "sintetica"])
        album_imagen.append([id_alb, id_alb, "true"])
        for pista in range(1, pistas_por_album[id_alb] + 1):
            id_c += 1
            tema = rng.choice(list(TEMAS))
            sec = rng.choice([t for t in TEMAS if t != tema])
            lang = info["lang"] if rng.random() < 0.85 else rng.choice(IDIOMAS)[1]
            instrumental = genero[0] == "Clásica" and rng.random() < 0.5
            titulo = titulo_cancion(rng, lang, tema)
            dur = rng.randint(120, 320)
            canciones.append([id_c, titulo, dur, "true" if rng.random() < 0.1 else "false", f_alb.isoformat()])
            album_cancion.append([id_alb, id_c, pista])
            cancion_artista.append([id_c, art, "principal"])
            if rng.random() < 0.2 and P["artistas"] > 1:
                inv = rng.choice([a for a in art_info if a != art])
                cancion_artista.append([id_c, inv, "invitado"])
            gen_ids = {info["genero"] + 1}
            if rng.random() < 0.25:
                gen_ids.add(rng.randrange(len(GENEROS)) + 1)
            cancion_genero += [[id_c, g] for g in sorted(gen_ids)]
            cancion_tema.append([id_c, tema_id[tema], "metadatos"])
            if rng.random() < 0.3:
                cancion_tema.append([id_c, tema_id[sec], "automatico"])
            song_info[id_c] = dict(tema=tema, lang=lang, genero=info["genero"], artista=art, dur=dur,
                                   tiene_letra=not instrumental, titulo=titulo)
            # audio (1, y 2 en el 10 % de los casos)
            for _ in range(2 if rng.random() < 0.1 else 1):
                id_au += 1
                ruta_aud = f"audios/{id_au}.wav"
                d = escribir_audio(destino / ruta_aud, rng, genero)
                audios.append([id_au, id_c, ruta_aud, "wav", f"{d:.3f}", 8000])
            # letras
            if not instrumental:
                versiones = [(lang, "v1")]
                if rng.random() < 0.05:  # traducción: misma canción, otro idioma
                    otro = rng.choice([i for _, i in IDIOMAS if i != lang])
                    versiones.append((otro, "v1"))
                for l, ver in versiones:
                    id_l += 1
                    texto = generar_letra(rng, l, tema, sec)
                    nombre_arch = f"{id_c}_{l}_{ver}.txt"
                    cabecera = (f"ID_CANCION: {id_c}\nIDIOMA: {l}\nVERSION: {ver}\n"
                                f"FUENTE: generador sintetico\nLICENCIA: sintetica\n---\n")
                    (destino / "letras" / nombre_arch).write_text(cabecera + texto, encoding="utf-8")
                    letras_meta.append([id_l, id_c, iso_a_id[l], f"letras/{nombre_arch}", ver, tema])

    # --- usuarios, preferencias, listas e interacciones
    usuarios, pref_gen, pref_art, pref_tem, listas, lista_canc, inter = [], [], [], [], [], [], []
    por_genero: dict[int, list[int]] = {}
    for cid, s in song_info.items():
        por_genero.setdefault(s["genero"], []).append(cid)
    todas = list(song_info)
    id_lista = 0
    for u in range(1, P["usuarios"] + 1):
        nombre = f"{rng.choice(NOMBRES)} {rng.choice(APELLIDOS)}"
        usuarios.append([u, nombre, f"usuario{u}@ejemplo.com",
                         (datetime.combine(fecha_base, datetime.min.time()) - timedelta(days=rng.randint(30, 900))).isoformat(sep=" "),
                         rng.choice(ZONAS), rng.choice(IDIOMAS)[1]])
        gens = rng.sample(range(len(GENEROS)), rng.randint(2, 3))
        for g in gens:
            pref_gen.append([u, g + 1, round(rng.uniform(0.4, 1.0), 3), rng.choice(["declarada", "inferida"])])
        arts = {song_info[c]["artista"] for g in gens for c in rng.sample(por_genero.get(g, todas), min(3, len(por_genero.get(g, todas))))}
        for a in list(arts)[: rng.randint(1, 3)]:
            pref_art.append([u, a, round(rng.uniform(0.4, 1.0), 3), rng.choice(["declarada", "inferida"])])
        for t in rng.sample(list(TEMAS), rng.randint(1, 2)):
            pref_tem.append([u, tema_id[t], round(rng.uniform(0.4, 1.0), 3), rng.choice(["declarada", "inferida"])])
        for _ in range(rng.randint(0, 2)):
            id_lista += 1
            listas.append([id_lista, u, f"Lista {id_lista}", "Lista sintética", "true" if rng.random() < 0.3 else "false"])
            pool = [c for g in gens for c in por_genero.get(g, [])] or todas
            for pos, c in enumerate(rng.sample(pool, min(len(pool), rng.randint(3, 8))), 1):
                lista_canc.append([id_lista, c, pos])
        pool_pref = [c for g in gens for c in por_genero.get(g, [])] or todas
        for _ in range(P["inter_por_usuario"]):
            c = rng.choice(pool_pref) if rng.random() < 0.7 else rng.choice(todas)
            t = rng.choices(["reproduccion", "me_gusta", "omitir", "guardar", "compartir"], [80, 8, 5, 4, 3])[0]
            ts = datetime.combine(fecha_base, datetime.min.time()) - timedelta(seconds=rng.randint(0, 365 * 86400))
            if t == "reproduccion":
                completa = rng.random() < 0.6
                dur = song_info[c]["dur"] if completa else rng.randint(5, max(6, song_info[c]["dur"] - 1))
                inter.append([u, c, t, ts.isoformat(sep=" "), dur, "true" if completa else "false",
                              rng.choice(["busqueda", "recomendacion", "lista", "explorar"])])
            else:
                inter.append([u, c, t, ts.isoformat(sep=" "), "", "", rng.choice(["lista", "explorar", "recomendacion"])])

    # --- preguntas de evaluación (una por tema e idioma) con su ground truth
    preguntas, pregunta_canc = [], []
    id_p = 0
    con_letra = {c: s for c, s in song_info.items() if s["tiene_letra"]}
    letra_langs: dict[int, set] = {}
    for _, cid, idi, *_ in letras_meta:
        letra_langs.setdefault(cid, set()).add(idi)
    for tema in TEMAS:
        for _, lang in IDIOMAS:
            id_p += 1
            nps = rng.sample(LEX[lang][tema], 3)
            texto = f"{PREFIJO_PREGUNTA[lang]} {nps[0]}, {nps[1]} {CONJ[lang]} {nps[2]}"
            preguntas.append([id_p, texto, "texto", f"Canciones cuya temática principal es {tema}.", iso_a_id[lang]])
            for c, s in con_letra.items():
                if s["tema"] == tema:
                    rel = 2 if iso_a_id[lang] in letra_langs.get(c, set()) else 1
                    pregunta_canc.append([id_p, c, rel])

    # --- escritura de CSV
    _csv(cat / "idioma.csv", ["id_idioma", "nombre", "codigo_iso"], [list(i) for i in idiomas])
    _csv(cat / "pais.csv", ["id_pais", "nombre"], [[i, n] for i, n, _ in paises])
    _csv(cat / "sello_discografico.csv", ["id_sello", "nombre"], [list(s) for s in sellos])
    _csv(cat / "genero.csv", ["id_genero", "nombre"], [list(g) for g in generos])
    _csv(cat / "tema.csv", ["id_tema", "nombre", "descripcion"], [list(t) for t in temas])
    _csv(cat / "artista.csv", ["id_artista", "nombre_artistico", "tipo_artista", "id_pais", "fecha_inicio"], artistas)
    _csv(cat / "album.csv", ["id_album", "titulo", "fecha_lanzamiento", "tipo_lanzamiento", "id_sello"], albumes)
    _csv(cat / "imagen.csv", ["id_imagen", "ruta_archivo", "descripcion", "texto_alternativo", "fuente", "licencia"], imagenes)
    _csv(cat / "cancion.csv", ["id_cancion", "titulo", "duracion_segundos", "es_explicita", "fecha_lanzamiento"], canciones)
    _csv(cat / "album_imagen.csv", ["id_album", "id_imagen", "es_portada_principal"], album_imagen)
    _csv(cat / "album_cancion.csv", ["id_album", "id_cancion", "numero_pista"], album_cancion)
    _csv(cat / "cancion_artista.csv", ["id_cancion", "id_artista", "rol"], cancion_artista)
    _csv(cat / "cancion_genero.csv", ["id_cancion", "id_genero"], cancion_genero)
    _csv(cat / "cancion_tema.csv", ["id_cancion", "id_tema", "metodo_asignacion"], cancion_tema)
    _csv(cat / "archivo_audio.csv", ["id_audio", "id_cancion", "ubicacion_archivo", "formato", "duracion_segundos", "frecuencia_muestreo"], audios)
    _csv(cat / "letra.csv", ["id_letra", "id_cancion", "id_idioma", "archivo", "version", "tema_sintetico"], letras_meta)
    _csv(cat / "usuario.csv", ["id_usuario", "nombre", "email", "fecha_registro", "zona_horaria", "idioma_preferido"], usuarios)
    _csv(cat / "preferencia_genero.csv", ["id_usuario", "id_genero", "peso", "origen_preferencia"], pref_gen)
    _csv(cat / "preferencia_artista.csv", ["id_usuario", "id_artista", "peso", "origen_preferencia"], pref_art)
    _csv(cat / "preferencia_tema.csv", ["id_usuario", "id_tema", "peso", "origen_preferencia"], pref_tem)
    _csv(cat / "lista_reproduccion.csv", ["id_lista", "id_usuario", "nombre", "descripcion", "es_publica"], listas)
    _csv(cat / "lista_cancion.csv", ["id_lista", "id_cancion", "posicion"], lista_canc)
    _csv(cat / "interaccion_usuario.csv", ["id_usuario", "id_cancion", "tipo_interaccion", "fecha_hora",
                                           "duracion_escuchada_segundos", "completada", "origen"], inter)
    _csv(cat / "pregunta_evaluacion.csv", ["id_pregunta", "texto_pregunta", "tipo_consulta", "ground_truth", "id_idioma"], preguntas)
    _csv(cat / "pregunta_evaluacion_cancion.csv", ["id_pregunta", "id_cancion", "relevancia"], pregunta_canc)

    return dict(perfil=perfil, artistas=len(artistas), albumes=len(albumes), canciones=len(canciones),
                letras=len(letras_meta), audios=len(audios), portadas=len(imagenes), usuarios=len(usuarios),
                interacciones=len(inter), preguntas=len(preguntas), destino=str(destino))
