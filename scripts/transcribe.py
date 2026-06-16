#!/usr/bin/env python3
"""
Audio Transcription Script using faster-whisper
Part of audio-transcription-whisper skill

Usage:
    python transcribe.py <audio_file> [--model base|tiny|small|medium|large]

Example:
    python transcribe.py interview.mp3
    python transcribe.py meeting.wav --model small
"""

import sys
import os
import argparse

# Add hermes-agent venv to path
sys.path.insert(0, '/usr/local/lib/hermes-agent/venv/lib/python3.11/site-packages')

try:
    from faster_whisper import WhisperModel
except ImportError as e:
    print("❌ Error: faster-whisper not found")
    print("Make sure you're using the hermes-agent Python environment")
    sys.exit(1)


def transcribe_audio(audio_path, model_size="base", output_file=None):
    """
    Transcribe audio file to text using faster-whisper.
    
    Args:
        audio_path: Path to audio file (mp3, wav, m4a, etc.)
        model_size: Whisper model size (tiny, base, small, medium, large)
        output_file: Optional path to save transcript
    
    Returns:
        dict with segments, full_text, language, duration
    """
    
    if not os.path.exists(audio_path):
        print(f"❌ Error: File not found: {audio_path}")
        return None
    
    print(f"🎤 Loading Whisper model ({model_size})...")
    print(f"   Using cached model from: /root/.cache/huggingface/hub")
    
    try:
        model = WhisperModel(
            model_size, 
            device="cpu", 
            compute_type="int8",
            download_root="/root/.cache/huggingface/hub"
        )
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None
    
    print(f"📝 Transcribing: {audio_path}")
    print("   This may take a moment...\n")
    
    try:
        segments, info = model.transcribe(audio_path, beam_size=5)
    except Exception as e:
        print(f"❌ Error during transcription: {e}")
        return None
    
    # Collect results
    results = {
        "language": info.language,
        "language_probability": info.language_probability,
        "duration": info.duration,
        "segments": [],
        "full_text": ""
    }
    
    text_parts = []
    
    print("="*70)
    print("TRANSCRIPTION")
    print("="*70)
    print(f"Language: {info.language} ({info.language_probability:.0%} confidence)")
    print(f"Duration: {info.duration:.1f} seconds\n")
    print("-"*70)
    
    for segment in segments:
        segment_data = {
            "start": segment.start,
            "end": segment.end,
            "text": segment.text
        }
        results["segments"].append(segment_data)
        text_parts.append(segment.text)
        
        print(f"[{segment.start:06.2f}s → {segment.end:06.2f}s] {segment.text}")
    
    results["full_text"] = " ".join(text_parts)
    
    print("-"*70)
    print("\n" + "="*70)
    print("FULL TRANSCRIPT")
    print("="*70)
    print(results["full_text"])
    print("="*70)
    
    # Save to file if requested
    if output_file:
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"Audio File: {audio_path}\n")
                f.write(f"Language: {results['language']}\n")
                f.write(f"Duration: {results['duration']:.1f}s\n")
                f.write(f"Model: {model_size}\n")
                f.write("="*70 + "\n\n")
                f.write(results["full_text"])
                f.write("\n\n" + "="*70 + "\n")
                f.write("TIMESTAMPS:\n")
                f.write("="*70 + "\n")
                for seg in results["segments"]:
                    f.write(f"[{seg['start']:06.2f}s → {seg['end']:06.2f}s] {seg['text']}\n")
            print(f"\n✅ Saved to: {output_file}")
        except Exception as e:
            print(f"\n⚠️  Error saving file: {e}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio files to text using Whisper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s interview.mp3
  %(prog)s meeting.wav --model small
  %(prog)s podcast.mp3 --output transcript.txt
        """
    )
    
    parser.add_argument("audio_file", help="Path to audio file")
    parser.add_argument(
        "--model", "-m",
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size (default: base)"
    )
    parser.add_argument(
        "--output", "-o",
        help="Save transcript to file"
    )
    
    args = parser.parse_args()
    
    result = transcribe_audio(args.audio_file, args.model, args.output)
    
    if result:
        return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())
