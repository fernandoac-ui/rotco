# Cómo se arma el reel

- `reel.py`: la edición completa. Contiene la lista de cortes (`SEGS`), los efectos globales (`WHIPS`, `FLASHES`, `SHAKES`, `PUNCHES`, `CHROMA`) y los títulos (`build_titles`). Genera video 1080x1920 a 30 fps sin audio.
  - Previsualización rápida, sin IA: `python3 tools/reel.py out.mp4 --preview`
  - Fotogramas sueltos: `python3 tools/reel.py carpeta --preview --frames 8.1,24.1`
  - Final con escalado IA: `python3 tools/reel.py build/reel_video_sr.mp4 --model realesr-general-x4v3.onnx`
- `build_sr_onnx.py`: convierte los pesos oficiales de Real-ESRGAN (`realesr-general-x4v3.pth`, de los releases de xinntao/Real-ESRGAN) a ONNX sin necesidad de torch.
- `mix_audio.py`: mezcla la música, los efectos y los gritos reales de Clip_B, y normaliza a -14 LUFS. Con `--no-music` saca solo los efectos.
- Música y efectos generados con ElevenLabs, en `audio/`. Tipografía Anton (licencia OFL) en `fonts/`, más Inter Display.

Estructura musical (120 BPM): build de 0 a 8 s, drop A de 8 a 22, putt de 22 a 24, drop B de 24 a 36, respiro de 36 a 40, fotos de 40 a 42 y cierre de 42 a 45.4.
