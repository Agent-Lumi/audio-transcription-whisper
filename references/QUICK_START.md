# Quick reference for audio transcription

## One-liner transcription

```python
import sys
sys.path.insert(0, '/usr/local/lib/hermes-agent/venv/lib/python3.11/site-packages')
from faster_whisper import WhisperModel

model = WhisperModel("base", device="cpu", compute_type="int8", download_root="/root/.cache/huggingface/hub")
segments, info = model.transcribe("audio.mp3", beam_size=5)

for seg in segments:
    print(f"[{seg.start:.1f}s] {seg.text}")
```

## Command line

```bash
python ~/.hermes/skills/media/audio-transcription-whisper/scripts/transcribe.py audio.mp3
```

## Key points

- Uses cached model at `/root/.cache/huggingface/hub/models--Systran--faster-whisper-base/`
- Supports MP3, WAV, M4A, OGG, FLAC
- Auto-detects language
- Base model = good balance of speed/accuracy
- 100% local - no cloud, no API keys