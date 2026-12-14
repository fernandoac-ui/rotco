# Cómo se arma el reel

- `reel.py`: la edición completa. Contiene la lista de cortes (`SEGS`), los efectos globales (`WHIPS`, `FLASHES`, `SHAKES`, `PUNCHES`, `CHROMA`) y los títulos (`build_titles`). Genera video 1080x1920 a 30 fps sin audio.
  - Previsualización rápida, sin IA: `python3 tools/reel.py out.mp4 --preview`
  - Fotogramas sueltos: `python3 tools/reel.py carpeta --preview --frames 8.1,24.1`
  - Final con escalado IA: `python3 tools/reel.py build/reel_video_sr.mp4 --model realesr-general-x4v3.onnx`
- `build_sr_onnx.py`: convierte los pesos oficiales de Real-ESRGAN (`realesr-general-x4v3.pth`, de los releases de xinntao/Real-ESRGAN) a ONNX sin necesidad de torch.
- `mix_audio.py`: mezcla la música, los efectos y los gritos reales de Clip_B, y normaliza a -14 LUFS. Con `--no-music` saca solo los efectos.
- Música y efectos generados con ElevenLabs, en `audio/`. Tipografía Anton (licencia OFL) en `fonts/`, más Inter Display.

Estructura musical (120 BPM): build de 0 a 8 s, drop A de 8 a 22, putt de 22 a 24, drop B de 24 a 36, respiro de 36 a 40, fotos de 40 a 42 y cierre de 42 a 45.4.

# Teaser de Cadii para Story

- `teaser.py`: video 1080x1920 a 30 fps, 11.5 s. Usa el swing de `IMG_9823.mov` con el tracer en azul marino Cadii (#01183F, con halo blanco suave para que se separe del cielo), la frase "Something's in the air." y el cierre con el logo.
  - Línea de tiempo: golpe en el s 2.6; frase de 3.05 a 6.0; fundido a crema de 6.0 a 6.7, donde la línea queda sola, la bajada se completa hasta el aterrizaje y se convierte en el pajarito (6.65 a 7.45); "cadii" se escribe de 7.25 a 8.35; COMING SOON a partir de 8.45.
  - Fotogramas sueltos: `python3 tools/teaser.py carpeta --frames 4.6,7.8`
  - Video: `python3 tools/teaser.py build/teaser_video.mp4`
- `mix_teaser.sh`: sonido real del golpe y del amanecer, música `teaser_music_b.mp3`, whoosh en el fundido y brillo en el logo; normaliza a -14 LUFS. La versión sin música aplica la misma ganancia: `tools/mix_teaser.sh build/mix_teaser_nomusic.wav --no-music 3.82`
- Tipografía Cormorant Garamond Medium Italic (licencia OFL) en `fonts/`; COMING SOON en Inter Medium.

# Tracer de putt

- `putt_tracer.py`: línea azul marino sobre el green para `IMG_6779.mov`, con la cámara en mano.
  - Análisis (se guarda en `build/putt_cache.pkl`):
    - Candidatos de bola amarilla con min(R,G) − B > 120.
    - Movimiento de cámara: homografía del plano del green, registrada directo contra el cuadro 130. Solo usa puntos del pasto y excluye al jugador; las bolas fijas quedan estables a ~1 px.
    - Seguimiento de la bola con predicción de velocidad. Ignora las dos bolas que ya estaban junto a la bandera lejana.
  - Render:
    - La trayectoria suavizada se proyecta en cada cuadro.
    - El ancho se adelgaza con la perspectiva (diámetro de la bola = 0.081 × (y − 877)).
    - Solo se pinta donde hay pasto, así que el putter, el bastón, los zapatos y la bola quedan delante de la línea.
  - Uso: `python3 tools/putt_tracer.py entregables/tracer_putt.mp4 --start 2.4 --end 9.1`, o `--frames 4.6,6.2` para fotogramas sueltos.
