-- =====================================================================
-- 05 · Triggers de coherencia entre lo relacional y lo vectorial
-- =====================================================================

-- 1) El modelo debe pertenecer a la modalidad de la tabla y su dimensión debe coincidir.
--    Se instala en las 6 tablas de embeddings; TG_ARGV[0] es la modalidad esperada.
CREATE OR REPLACE FUNCTION fn_trg_validar_modelo_embedding() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE v_mod VARCHAR; v_dim INTEGER;
BEGIN
  SELECT modalidad, dimension INTO v_mod, v_dim
    FROM modelo_embedding WHERE id_modelo = NEW.id_modelo;
  IF v_mod IS DISTINCT FROM TG_ARGV[0] THEN
    RAISE EXCEPTION 'El modelo % es de modalidad %, pero % requiere %',
      NEW.id_modelo, COALESCE(v_mod, '(inexistente)'), TG_TABLE_NAME, TG_ARGV[0];
  END IF;
  IF vector_dims(NEW.vector_embedding) <> v_dim THEN
    RAISE EXCEPTION 'El vector tiene % dimensiones y el modelo % declara %',
      vector_dims(NEW.vector_embedding), NEW.id_modelo, v_dim;
  END IF;
  RETURN NEW;
END;
$$;

CREATE TRIGGER trg_embedding_texto_modelo BEFORE INSERT OR UPDATE ON embedding_texto
  FOR EACH ROW EXECUTE FUNCTION fn_trg_validar_modelo_embedding('texto');
CREATE TRIGGER trg_embedding_imagen_modelo BEFORE INSERT OR UPDATE ON embedding_imagen
  FOR EACH ROW EXECUTE FUNCTION fn_trg_validar_modelo_embedding('clip');
CREATE TRIGGER trg_embedding_audio_modelo BEFORE INSERT OR UPDATE ON embedding_audio
  FOR EACH ROW EXECUTE FUNCTION fn_trg_validar_modelo_embedding('audio');
CREATE TRIGGER trg_embedding_consulta_texto_modelo BEFORE INSERT OR UPDATE ON embedding_consulta_texto
  FOR EACH ROW EXECUTE FUNCTION fn_trg_validar_modelo_embedding('texto');
CREATE TRIGGER trg_embedding_consulta_clip_modelo BEFORE INSERT OR UPDATE ON embedding_consulta_clip
  FOR EACH ROW EXECUTE FUNCTION fn_trg_validar_modelo_embedding('clip');
CREATE TRIGGER trg_embedding_consulta_audio_modelo BEFORE INSERT OR UPDATE ON embedding_consulta_audio
  FOR EACH ROW EXECUTE FUNCTION fn_trg_validar_modelo_embedding('audio');

-- 2) Si cambia el texto de una letra, sus fragmentos (y por cascada sus embeddings) quedan
--    obsoletos: se eliminan para que se vuelvan a generar (cli embed / ingest).
CREATE OR REPLACE FUNCTION fn_trg_letra_modificada() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  DELETE FROM fragmento_letra WHERE id_letra = NEW.id_letra;
  RETURN NEW;
END;
$$;
CREATE TRIGGER trg_letra_modificada AFTER UPDATE OF texto ON letra
  FOR EACH ROW WHEN (OLD.texto IS DISTINCT FROM NEW.texto)
  EXECUTE FUNCTION fn_trg_letra_modificada();

-- 3) Si cambia el archivo de una imagen o de un audio, su embedding queda obsoleto.
CREATE OR REPLACE FUNCTION fn_trg_imagen_modificada() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  DELETE FROM embedding_imagen WHERE id_imagen = NEW.id_imagen;
  RETURN NEW;
END;
$$;
CREATE TRIGGER trg_imagen_modificada AFTER UPDATE OF ruta_archivo ON imagen
  FOR EACH ROW WHEN (OLD.ruta_archivo IS DISTINCT FROM NEW.ruta_archivo)
  EXECUTE FUNCTION fn_trg_imagen_modificada();

CREATE OR REPLACE FUNCTION fn_trg_audio_modificado() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  DELETE FROM embedding_audio WHERE id_audio = NEW.id_audio;
  RETURN NEW;
END;
$$;
CREATE TRIGGER trg_audio_modificado AFTER UPDATE OF ubicacion_archivo ON archivo_audio
  FOR EACH ROW WHEN (OLD.ubicacion_archivo IS DISTINCT FROM NEW.ubicacion_archivo)
  EXECUTE FUNCTION fn_trg_audio_modificado();

-- 4) Coherencia de un resultado de búsqueda:
--    · el embedding de audio debe pertenecer a un audio de la canción recuperada;
--    · si la consulta fijó una estrategia de chunking, el fragmento debe ser de esa estrategia.
CREATE OR REPLACE FUNCTION fn_trg_resultado_coherencia() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE v_estrategia_consulta SMALLINT; v_estrategia_fragmento SMALLINT;
BEGIN
  IF NEW.id_embedding_audio IS NOT NULL THEN
    IF NOT EXISTS (SELECT 1 FROM embedding_audio ea
                     JOIN archivo_audio aa ON aa.id_audio = ea.id_audio
                    WHERE ea.id_embedding_audio = NEW.id_embedding_audio
                      AND aa.id_cancion = NEW.id_cancion) THEN
      RAISE EXCEPTION 'El embedding de audio % no pertenece a la canción %',
        NEW.id_embedding_audio, NEW.id_cancion;
    END IF;
  END IF;
  IF NEW.id_fragmento IS NOT NULL THEN
    SELECT id_estrategia INTO v_estrategia_consulta FROM consulta WHERE id_consulta = NEW.id_consulta;
    IF v_estrategia_consulta IS NOT NULL THEN
      SELECT id_estrategia INTO v_estrategia_fragmento FROM fragmento_letra WHERE id_fragmento = NEW.id_fragmento;
      IF v_estrategia_fragmento <> v_estrategia_consulta THEN
        RAISE EXCEPTION 'El fragmento % es de otra estrategia de chunking que la consulta %',
          NEW.id_fragmento, NEW.id_consulta;
      END IF;
    END IF;
  END IF;
  RETURN NEW;
END;
$$;
CREATE TRIGGER trg_resultado_coherencia BEFORE INSERT OR UPDATE ON resultado_busqueda
  FOR EACH ROW EXECUTE FUNCTION fn_trg_resultado_coherencia();

-- 5) El contexto de una respuesta solo puede incluir resultados de su misma consulta.
CREATE OR REPLACE FUNCTION fn_trg_respuesta_contexto_coherencia() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  IF (SELECT id_consulta FROM respuesta_rag WHERE id_respuesta = NEW.id_respuesta)
     IS DISTINCT FROM
     (SELECT id_consulta FROM resultado_busqueda WHERE id_resultado = NEW.id_resultado) THEN
    RAISE EXCEPTION 'El resultado % no pertenece a la consulta de la respuesta %',
      NEW.id_resultado, NEW.id_respuesta;
  END IF;
  RETURN NEW;
END;
$$;
CREATE TRIGGER trg_respuesta_contexto_coherencia BEFORE INSERT OR UPDATE ON respuesta_contexto
  FOR EACH ROW EXECUTE FUNCTION fn_trg_respuesta_contexto_coherencia();

-- 6) Una interacción enlazada a un resultado debe ser del mismo usuario (si la consulta
--    no era anónima) y sobre una canción que ese resultado realmente devolvió.
CREATE OR REPLACE FUNCTION fn_trg_interaccion_coherencia() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE v_usuario_consulta BIGINT;
BEGIN
  IF NEW.id_resultado IS NULL THEN
    RETURN NEW;
  END IF;
  SELECT c.id_usuario INTO v_usuario_consulta
    FROM resultado_busqueda r JOIN consulta c ON c.id_consulta = r.id_consulta
   WHERE r.id_resultado = NEW.id_resultado;
  IF v_usuario_consulta IS NOT NULL AND v_usuario_consulta <> NEW.id_usuario THEN
    RAISE EXCEPTION 'El resultado % pertenece a una consulta de otro usuario', NEW.id_resultado;
  END IF;
  IF NOT EXISTS (
    SELECT 1 FROM resultado_busqueda r
     WHERE r.id_resultado = NEW.id_resultado
       AND (r.id_cancion = NEW.id_cancion
            OR EXISTS (SELECT 1 FROM fragmento_letra f JOIN letra l ON l.id_letra = f.id_letra
                        WHERE f.id_fragmento = r.id_fragmento AND l.id_cancion = NEW.id_cancion)
            OR EXISTS (SELECT 1 FROM album_imagen ai JOIN album_cancion ac ON ac.id_album = ai.id_album
                        WHERE ai.id_imagen = r.id_imagen AND ac.id_cancion = NEW.id_cancion))
  ) THEN
    RAISE EXCEPTION 'La canción % no fue devuelta por el resultado %', NEW.id_cancion, NEW.id_resultado;
  END IF;
  RETURN NEW;
END;
$$;
CREATE TRIGGER trg_interaccion_coherencia BEFORE INSERT OR UPDATE ON interaccion_usuario
  FOR EACH ROW EXECUTE FUNCTION fn_trg_interaccion_coherencia();
