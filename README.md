# 🎤 Audio Transcription with Whisper

> Local speech-to-text transcription using OpenAI's Whisper via faster-whisper

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Whisper](https://img.shields.io/badge/Powered%20by-Whisper-ff6b6b)](https://github.com/openai/whisper)

## 📖 Overview

This Hermes Agent skill provides **local, private, offline** audio transcription using OpenAI's Whisper speech recognition model via the optimized [faster-whisper](https://github.com/SYSTRAN/faster-whisper) implementation.

- ✅ **100% Local** — No cloud services, no API keys
- ✅ **Privacy First** — Audio never leaves your machine
- ✅ **Multi-language** — Supports 99 languages
- ✅ **Fast** — CTranslate2 backend for efficient CPU inference
- ✅ **Free** — Open source, no usage limits

## 🚀 Quick Start

### Prerequisites

This skill is designed for **Hermes Agent** environments where `faster-whisper` is pre-installed:

```bash
# Verify faster-whisper is available
python3 -c "import faster_whisper; print('✅ Ready')"
```

If not in Hermes Agent environment:
```bash
pip install faster-whisper
```

### Basic Usage

```python
import sys
sys.path.insert(0, '/usr/local/lib/hermes-agent/venv/lib/python3.11/site-packages')

from faster_whisper import WhisperModel

# Load model (auto-downloads on first use)
model = WhisperModel("base", device="cpu", compute_type="int8")

# Transcribe
segments, info = model.transcribe("audio.mp3", beam_size=5)

for segment in segments:
    print(f"[{segment.start:.2f}s → {segment.end:.2f}s] {segment.text}")
```

### Command Line Script

```bash
# Transcribe with default settings
python scripts/transcribe.py audio.mp3

# Use larger model for better accuracy
python scripts/transcribe.py audio.mp3 --model small

# Save to file
python scripts/transcribe.py audio.mp3 --output transcript.txt
```

## 📁 Repository Structure

```
audio-transcription-whisper/
├── SKILL.md                      # Hermes Agent skill definition
├── README.md                     # This file
├── LICENSE                       # MIT License
├── scripts/
│   └── transcribe.py            # Standalone transcription script
├── references/
│   └── USAGE.md                 # Detailed usage examples
└── .github/
    └── workflows/
        └── test.yml             # CI/CD pipeline
```

## 🎯 Features

### Supported Formats
- MP3, WAV, M4A, OGG, FLAC, WEBM
- Any format supported by ffmpeg

### Model Sizes

| Model | Size | RAM | Speed | Accuracy |
|-------|------|-----|-------|----------|
| tiny | 39 MB | ~1 GB | ⚡ Fastest | Good |
| **base** | 74 MB | ~1 GB | 🚀 Fast | Better |
| small | 244 MB | ~2 GB | ⚖️ Balanced | Good |
| medium | 769 MB | ~4 GB | 🐢 Slower | Better |
| large | 1.5 GB | ~8 GB | 🐌 Slowest | Best |

**Recommendation:** `base` model offers the best balance of speed and accuracy for most use cases.

### Language Support

Auto-detects 99 languages including:
- 🇺🇸 English (en)
- 🇪🇸 Spanish (es)
- 🇫🇷 French (fr)
- 🇩🇪 German (de)
- 🇨🇳 Chinese (zh)
- 🇯🇵 Japanese (ja)
- 🇰🇷 Korean (ko)
- 🇮🇳 Hindi (hi)
- 🇸🇦 Arabic (ar)
- And 90+ more...

## 📚 Examples

### Example 1: Interview Transcription

```python
import sys
sys.path.insert(0, '/usr/local/lib/hermes-agent/venv/lib/python3.11/site-packages')

from faster_whisper import WhisperModel

model = WhisperModel("base", device="cpu", compute_type="int8",
                     download_root="/root/.cache/huggingface/hub")

segments, info = model.transcribe("interview.mp3", beam_size=5)

print(f"Language: {info.language}")
print(f"Duration: {info.duration:.1f}s\n")

full_text = []
for segment in segments:
    print(f"[{segment.start:.2f}s → {segment.end:.2f}s] {segment.text}")
    full_text.append(segment.text)

print("\nFull Transcript:")
print(" ".join(full_text))
```

**Output:**
```
Language: en
Duration: 124.7s

[0.00s → 11.36s] Good job. Glad to see things are going well...
[11.36s → 21.92s] Andrea told me about your outstanding numbers...
...

Full Transcript:
Good job. Glad to see things are going well and business...
```

### Example 2: Meeting Minutes

```python
# Transcribe and format as meeting minutes
segments, info = model.transcribe("meeting.wav")

print("# Meeting Transcript\n")
print(f"*Date: {datetime.now().strftime('%Y-%m-%d')}*")
print(f"*Duration: {info.duration//60}m {info.duration%60:.0f}s*\n")

for i, segment in enumerate(segments, 1):
    minutes = int(segment.start // 60)
    seconds = int(segment.start % 60)
    print(f"**{minutes:02d}:{seconds:02d}** — {segment.text}\n")
```

### Example 3: Batch Processing

```python
import os
import glob

audio_files = glob.glob("recordings/*.mp3")

for audio_file in audio_files:
    print(f"Processing: {audio_file}")
    segments, info = model.transcribe(audio_file)
    
    output_file = audio_file.replace(".mp3", ".txt")
    with open(output_file, 'w') as f:
        for segment in segments:
            f.write(f"{segment.text} ")
    
    print(f"Saved: {output_file}\n")
```

## 🔧 Advanced Usage

### Word-Level Timestamps

```python
segments, _ = model.transcribe("audio.mp3", word_timestamps=True)

for segment in segments:
    for word in segment.words:
        print(f"[{word.start:.2f}] {word.word}")
```

### Language Detection Only

```python
_, info = model.transcribe("audio.mp3", task="detect_language")
print(f"Detected: {info.language} ({info.language_probability:.0%})")
```

### Translation to English

```python
segments, _ = model.transcribe("audio_spanish.mp3", task="translate")
for segment in segments:
    print(segment.text)  # English translation
```

## ⚙️ Configuration

### Environment Variables

```bash
# Model cache directory
export WHISPER_CACHE_DIR="/path/to/cache"

# Number of threads for inference
export CT2_NUM_THREADS=4

# Use GPU (if available)
export CT2_USE_CUDA=1
```

### Python Integration

```python
import os

# Set cache location
os.environ["HF_HOME"] = "/custom/cache/path"

# Configure compute type
model = WhisperModel("base", device="cpu", compute_type="float16")
```

## 🐛 Troubleshooting

### Import Error

```python
# Ensure hermes-agent venv is in path
import sys
sys.path.insert(0, '/usr/local/lib/hermes-agent/venv/lib/python3.11/site-packages')
```

### Model Download Fails

```bash
# Clear cache and retry
rm -rf /root/.cache/huggingface/hub/models--Systran--faster-whisper-*
```

### Audio Format Issues

```bash
# Convert to supported format
ffmpeg -i input.m4a -ar 16000 -ac 1 -c:a libmp3lame output.mp3
```

### Out of Memory

- Use smaller model (`tiny` or `base`)
- Close other applications
- Process audio in chunks

## 📝 Use Cases

- 🎙️ **Voice Messages** — Convert Telegram/WhatsApp voice notes to text
- 📹 **Meeting Minutes** — Transcribe Zoom/Teams recordings
- 🎧 **Podcasts** — Create show notes from episodes
- 📚 **Research** — Interview transcription for qualitative analysis
- ♿ **Accessibility** — Generate subtitles for videos
- 🌐 **Translation** — Transcribe then translate foreign language audio

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) — Original Whisper model
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — CTranslate2 implementation
- [CTranslate2](https://github.com/OpenNMT/CTranslate2) — Fast inference engine
- [Hermes Agent](https://github.com/NousResearch/hermes-agent) — The agent framework

## 🔗 Links

- [Hermes Agent Documentation](https://hermes-agent.nousresearch.com/docs)
- [Whisper Paper](https://arxiv.org/abs/2212.04356)
- [Hugging Face Model](https://huggingface.co/Systran)

---

**Made with ❤️ for Hermes Agent by Agent-Lumi**
