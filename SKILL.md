---
name: audio-transcription-whisper
description: Transcribe audio files to text using faster-whisper (local Whisper implementation)
author: Agent-Lumi
tags: [audio, transcription, whisper, speech-to-text, stt]
requirements:
  - python3
  - faster-whisper (in hermes-agent venv)
  - ffmpeg (for audio processing)
  - ~500MB disk space for base model
---

# Audio Transcription with Whisper

Transcribe audio files (MP3, WAV, M4A, OGG, etc.) to text using OpenAI's Whisper model via the faster-whisper implementation.

## When to Use

- Converting voice messages to text
- Transcribing meetings, interviews, or calls
- Processing podcasts or audio content
- Creating subtitles from audio
- Accessibility: converting audio to readable text

## Requirements

This skill relies on `faster-whisper` which is pre-installed in the hermes-agent Python environment:

```
/usr/local/lib/hermes-agent/venv/lib/python3.11/site-packages/faster_whisper
```

The base model (~39MB) is cached at:
```
/root/.cache/huggingface/hub/models--Systran--faster-whisper-base/
```

## Usage

### Basic Transcription

```python
import sys
sys.path.insert(0, '/usr/local/lib/hermes-agent/venv/lib/python3.11/site-packages')

from faster_whisper import WhisperModel

# Load model (cached)
model = WhisperModel("base", device="cpu", compute_type="int8", 
                     download_root="/root/.cache/huggingface/hub")

# Transcribe audio
segments, info = model.transcribe("/path/to/audio.mp3", beam_size=5)

# Print results
print(f"Language: {info.language}")
print(f"Duration: {info.duration:.1f}s")

for segment in segments:
    print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")
```

### Full Text Output

```python
full_text = " ".join([segment.text for segment in segments])
print(full_text)
```

## Supported Formats

- MP3
- WAV
- M4A
- OGG
- FLAC
- WEBM
- Most audio formats supported by ffmpeg

## Model Options

| Model | Size | Speed | Accuracy | Use Case |
|-------|------|-------|----------|----------|
| tiny | ~39MB | Fastest | Good | Quick drafts, short audio |
| base | ~74MB | Fast | Better | General purpose (default) |
| small | ~244MB | Medium | Good | Longer audio, better accuracy |
| medium | ~769MB | Slower | Better | Critical transcription |
| large | ~1.5GB | Slowest | Best | Maximum accuracy |

**Note:** The base model is cached and loads quickly. Larger models require download.

## Language Support

Whisper supports 99 languages including:
- English (en)
- Spanish (es)
- French (fr)
- German (de)
- Chinese (zh)
- Japanese (ja)
- Korean (ko)
- Arabic (ar)
- Hindi (hi)
- And many more...

Language is auto-detected with confidence score.

## Output Format

Each segment includes:
- `start`: Start time in seconds
- `end`: End time in seconds
- `text`: Transcribed text
- `words`: Word-level timestamps (optional)

## Example: Complete Transcription Script

```python
#!/usr/bin/env python3
"""
Transcribe audio file using faster-whisper
Usage: python transcribe.py <audio_file>
"""

import sys
sys.path.insert(0, '/usr/local/lib/hermes-agent/venv/lib/python3.11/site-packages')

from faster_whisper import WhisperModel
import os

def transcribe_audio(audio_path, model_size="base"):
    """Transcribe audio file to text."""
    
    if not os.path.exists(audio_path):
        print(f"Error: File not found: {audio_path}")
        return None
    
    print(f"🎤 Loading Whisper model ({model_size})...")
    model = WhisperModel(
        model_size, 
        device="cpu", 
        compute_type="int8",
        download_root="/root/.cache/huggingface/hub"
    )
    
    print(f"📝 Transcribing: {audio_path}")
    segments, info = model.transcribe(audio_path, beam_size=5)
    
    print(f"\n✅ Language: {info.language} ({info.language_probability:.0%} confidence)")
    print(f"⏱️  Duration: {info.duration:.1f} seconds\n")
    
    # Build full transcript with timestamps
    transcript_lines = []
    full_text_parts = []
    
    for segment in segments:
        line = f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}"
        transcript_lines.append(line)
        full_text_parts.append(segment.text)
        print(line)
    
    return {
        "segments": transcript_lines,
        "full_text": " ".join(full_text_parts),
        "language": info.language,
        "duration": info.duration
    }

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python transcribe.py <audio_file>")
        sys.exit(1)
    
    result = transcribe_audio(sys.argv[1])
    
    if result:
        print("\n" + "="*60)
        print("FULL TRANSCRIPT:")
        print("="*60)
        print(result["full_text"])
```

## Privacy

- ✅ **Local processing** — audio never leaves the machine
- ✅ **Offline capable** — once model is downloaded
- ✅ **No API keys** required
- ✅ **No cloud services** used

## Limitations

- Requires ~500MB RAM for base model
- CPU processing (GPU can be used but not configured here)
- Best with clear audio; background noise reduces accuracy
- Does not handle multiple speakers (diarization) automatically

## Troubleshooting

### Model Not Found
```bash
# Re-download model by clearing cache
rm -rf /root/.cache/huggingface/hub/models--Systran--faster-whisper-base
```

### Import Error
Make sure to add the hermes-agent venv to Python path:
```python
sys.path.insert(0, '/usr/local/lib/hermes-agent/venv/lib/python3.11/site-packages')
```

### Audio Format Issues
```bash
# Convert to supported format using ffmpeg
ffmpeg -i input.m4a -ar 16000 -ac 1 -c:a libmp3lame output.mp3
```

## References

- [faster-whisper GitHub](https://github.com/SYSTRAN/faster-whisper)
- [OpenAI Whisper](https://github.com/openai/whisper)
- [CTranslate2](https://github.com/OpenNMT/CTranslate2) — Backend for faster inference

## License

MIT License (faster-whisper)
