"""
Generate Coway product Short drafts (no browser, no upload).

Run from the project root:

    python scripts/coway_shorts.py products/<model> --script-only
    python scripts/coway_shorts.py products/<model> --voice-file my_voice.wav
    python scripts/coway_shorts.py products/<model>            # uses KittenTTS

See docs/CowayShorts.md.
"""

import argparse
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Coway Shorts draft generator")
    parser.add_argument("product_dir", help="Folder with factsheet.md and images/")
    parser.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "output", "draft"))
    parser.add_argument("--language", default="Thai", help="Script language (default: Thai)")
    parser.add_argument("--model", default=None, help="Ollama model name (default: config ollama_model)")
    parser.add_argument("--voice-file", default=None, help="Your own voice-over (wav/mp3) instead of TTS")
    parser.add_argument("--script-only", action="store_true", help="Only write script + caption notes")
    args = parser.parse_args()

    # Imports are deferred so --help works without the heavy dependencies.
    from config import get_ollama_model, assert_folder_structure
    from llm_provider import select_model, list_models
    from classes.CowayShort import CowayShort

    assert_folder_structure()

    model = args.model or get_ollama_model()
    if not model:
        models = list_models()
        if not models:
            print("No Ollama model available. Pull one or pass --model.")
            return 1
        model = models[0]
    select_model(model)

    short = CowayShort(args.product_dir, language=args.language)

    tts = None
    if not args.script_only and not args.voice_file:
        from classes.Tts import TTS

        tts = TTS()

    path = short.make_draft(
        out_dir=args.out_dir,
        tts_instance=tts,
        voice_file=args.voice_file,
        script_only=args.script_only,
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
