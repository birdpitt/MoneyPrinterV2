"""
Coway product Shorts: fact-sheet-grounded video drafts, no browser, no upload.

The pipeline is deliberately a "draft factory":

    products/<model>/factsheet.md + images/  ->  script (LLM, fact sheet only)
        -> voice-over -> subtitles -> mp4 + notes file in output/draft/

A human reviews every draft and posts it manually. Nothing here touches
Selenium, social platforms or e-mail.
"""

import os
import random
import re
import shutil
from datetime import datetime
from typing import Dict, List, Optional

from classes.YouTube import YouTube
from config import *
from status import *
from utils import *
from moviepy.editor import *
from moviepy.video.fx.all import crop
from moviepy.video.tools.subtitles import SubtitlesClip
from uuid import uuid4

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".aac", ".ogg")

SECTION_HIGHLIGHTS = "จุดเด่น"
SECTION_SPECS = "สเปก"
SECTION_ALLOWED = "พูดได้"
SECTION_FORBIDDEN = "ห้ามพูด"

_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_PLACEHOLDER_RE = re.compile(r"^\[.*\]$")


def parse_factsheet(text: str) -> Dict[str, List[str]]:
    """
    Parses a fact sheet (markdown, see products/_template/factsheet.md) into
    {heading: [lines]}. Bullet / numbering markers, empty items and untouched
    template placeholders such as "[วันที่]" are dropped.

    Args:
        text (str): Raw fact sheet text.

    Returns:
        sections (dict): Heading text -> list of cleaned lines.
    """
    sections: Dict[str, List[str]] = {}
    current: Optional[str] = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("##"):
            current = line.lstrip("#").strip()
            sections.setdefault(current, [])
            continue

        if line.startswith("#"):
            # Title line: stored under its own key so the model name is kept.
            sections.setdefault("__title__", []).append(line.lstrip("#").strip())
            continue

        # "- text", "* text", "1. text"
        cleaned = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", line).strip()
        if not cleaned or _PLACEHOLDER_RE.match(cleaned):
            continue

        # "หมวด: [เครื่องกรองน้ำ / ...]" -> an untouched template field
        if ":" in cleaned and _PLACEHOLDER_RE.match(cleaned.split(":", 1)[1].strip()):
            continue
        # "ราคา: " -> an empty template field
        if cleaned.endswith(":"):
            continue

        if current is not None:
            sections[current].append(cleaned)

    return sections


def find_section(sections: Dict[str, List[str]], key: str) -> List[str]:
    """Returns the lines of the first section whose heading contains `key`."""
    for heading, lines in sections.items():
        if key in heading:
            return lines
    return []


def extract_numbers(text: str) -> set:
    """Returns the numbers in `text`, normalised (no thousands separators)."""
    return {m.replace(",", "") for m in _NUMBER_RE.findall(text)}


class CowayShort(YouTube):
    """
    Generates review-ready Short drafts for one Coway product model.

    Subclasses YouTube to reuse its subtitle and TTS plumbing, but never opens
    a browser: YouTube.__init__ is intentionally not called.
    """

    def __init__(self, product_dir: str, language: str = "Thai") -> None:
        self._account_uuid = ""
        self._account_nickname = "coway"
        self._fp_profile_path = ""
        self._niche = "Coway"
        self._language = language

        self.images: List[str] = []
        self.product_dir = os.path.abspath(product_dir)
        self.product_name = os.path.basename(os.path.normpath(self.product_dir))
        self.script_problems: List[str] = []
        self.caption = ""

        factsheet_path = os.path.join(self.product_dir, "factsheet.md")
        if not os.path.isfile(factsheet_path):
            raise FileNotFoundError(f"factsheet.md not found in {self.product_dir}")

        with open(factsheet_path, "r", encoding="utf-8") as file:
            self.factsheet = file.read()

        self.sections = parse_factsheet(self.factsheet)

        if not find_section(self.sections, SECTION_HIGHLIGHTS):
            raise ValueError(
                f"factsheet.md for '{self.product_name}' has no entries under "
                f"'## {SECTION_HIGHLIGHTS}'. Fill it in before generating."
            )

        self.forbidden = find_section(self.sections, SECTION_FORBIDDEN)
        self.subject = self.product_name

    # ------------------------------------------------------------------ text

    def check_text(self, text: str) -> List[str]:
        """
        Checks generated text against the fact sheet.

        Returns:
            problems (list[str]): Human-readable problems; empty when clean.
        """
        problems: List[str] = []

        if not text or not text.strip():
            return ["empty output"]

        lowered = text.lower()
        for term in self.forbidden:
            if term and term.lower() in lowered:
                problems.append(f"contains forbidden phrase: {term}")

        allowed_numbers = extract_numbers(self.factsheet)
        unsupported = sorted(extract_numbers(text) - allowed_numbers)
        if unsupported:
            problems.append(
                "numbers not found in fact sheet: " + ", ".join(unsupported)
            )

        return problems

    def _grounding_rules(self) -> str:
        forbidden = "\n".join(f"- {item}" for item in self.forbidden) or "- (none listed)"
        return f"""
        FACT SHEET (the ONLY source of facts):
        ---
        {self.factsheet}
        ---

        RULES:
        - Use ONLY facts written in the fact sheet. Do not invent specs, prices, promotions, certifications, awards or health benefits.
        - Every number you write must appear in the fact sheet.
        - Do not compare with other brands by name.
        - NEVER say or imply any of the following:
        {forbidden}
        """

    def generate_script(self, max_attempts: int = 3) -> str:
        """
        Writes a voice-over script grounded in the fact sheet, retrying when
        the output breaks the fact sheet rules.

        Args:
            max_attempts (int): How many times to ask the LLM.

        Returns:
            script (str): The script (see self.script_problems for leftovers).
        """
        sentence_length = get_script_sentence_length()
        base_prompt = f"""
        Write a voice-over script for a short product video about the Coway product "{self.product_name}" in {sentence_length} short sentences.
        {self._grounding_rules()}
        STYLE:
        - Get straight to the point. No greeting, no "welcome to this video".
        - Plain spoken language, friendly, not pushy.
        - NO markdown, NO title, NO "voiceover"/"narrator" labels. Return ONLY the raw script.
        - Write the script in this language: {self.language}
        """

        prompt = base_prompt
        script = ""
        problems: List[str] = []

        for attempt in range(1, max_attempts + 1):
            script = re.sub(r"[*#]", "", self.generate_response(prompt) or "").strip()
            problems = self.check_text(script)

            if not problems:
                break

            if get_verbose():
                warning(f"Script attempt {attempt} had problems: {problems}")

            prompt = (
                base_prompt
                + "\nYour previous attempt had these problems, fix them:\n"
                + "\n".join(f"- {p}" for p in problems)
            )

        self.script = script
        self.script_problems = problems

        if problems:
            warning(f"Script still has problems after {max_attempts} attempts: {problems}")
        else:
            success("Script passed fact sheet checks.")

        return script

    def generate_caption(self) -> str:
        """
        Writes a short post caption (with hashtags) from the finished script.

        Returns:
            caption (str): The caption text.
        """
        prompt = f"""
        Write a short social media caption (max 3 lines) plus 3-5 hashtags for a video about the Coway product "{self.product_name}".
        The video script is: {self.script}
        {self._grounding_rules()}
        Return ONLY the caption and hashtags, no explanations. Write it in this language: {self.language}
        """
        caption = re.sub(r"\*", "", self.generate_response(prompt) or "").strip()
        problems = self.check_text(caption)
        if problems:
            warning(f"Caption has problems (review before posting): {problems}")
        self.caption_problems = problems
        self.caption = caption
        return caption

    def generate_script_to_speech(self, tts_instance) -> str:
        """
        Same as YouTube.generate_script_to_speech, but keeps Thai vowels and
        tone marks. (The base version strips every non-\\w character, and Thai
        combining marks are not \\w, so Thai text would be mangled.)
        """
        path = os.path.join(ROOT_DIR, ".mp", str(uuid4()) + ".wav")
        spoken = re.sub(r"[*#_`~|<>\[\]{}]", "", self.script)
        tts_instance.synthesize(spoken, path)
        self.tts_path = path
        return path

    # ---------------------------------------------------------------- media

    def load_images(self) -> List[str]:
        """Loads every image in <product>/images, sorted by file name."""
        images_dir = os.path.join(self.product_dir, "images")
        if not os.path.isdir(images_dir):
            raise FileNotFoundError(f"images/ folder not found in {self.product_dir}")

        self.images = [
            os.path.join(images_dir, name)
            for name in sorted(os.listdir(images_dir))
            if name.lower().endswith(IMAGE_EXTENSIONS)
        ]
        if not self.images:
            raise FileNotFoundError(f"No images ({', '.join(IMAGE_EXTENSIONS)}) in {images_dir}")

        return self.images

    @staticmethod
    def _pick_song() -> Optional[str]:
        songs_dir = os.path.join(ROOT_DIR, "Songs")
        if not os.path.isdir(songs_dir):
            return None
        songs = [
            os.path.join(songs_dir, name)
            for name in sorted(os.listdir(songs_dir))
            if name.lower().endswith(AUDIO_EXTENSIONS)
        ]
        return random.choice(songs) if songs else None

    def combine(self) -> str:
        """
        Combines the product images, voice-over, subtitles and (optional)
        background music into a 1080x1920 mp4 inside .mp/.

        Differences from YouTube.combine: background music is optional (no
        Songs/ folder is fine) and images are never AI-generated.
        """
        out_path = os.path.join(ROOT_DIR, ".mp", str(uuid4()) + ".mp4")
        tts_clip = AudioFileClip(self.tts_path)
        max_duration = tts_clip.duration
        req_dur = max_duration / len(self.images)

        generator = lambda txt: TextClip(
            txt,
            font=os.path.join(get_fonts_dir(), get_font()),
            fontsize=100,
            color="#FFFF00",
            stroke_color="black",
            stroke_width=5,
            size=(1080, 1920),
            method="caption",
        )

        clips = []
        tot_dur = 0
        while tot_dur < max_duration:
            for image_path in self.images:
                clip = ImageClip(image_path)
                clip.duration = req_dur
                clip = clip.set_fps(30)

                if round((clip.w / clip.h), 4) < 0.5625:
                    clip = crop(
                        clip,
                        width=clip.w,
                        height=round(clip.w / 0.5625),
                        x_center=clip.w / 2,
                        y_center=clip.h / 2,
                    )
                else:
                    clip = crop(
                        clip,
                        width=round(0.5625 * clip.h),
                        height=clip.h,
                        x_center=clip.w / 2,
                        y_center=clip.h / 2,
                    )
                clips.append(clip.resize((1080, 1920)))
                tot_dur += req_dur

        final_clip = concatenate_videoclips(clips).set_fps(30)

        subtitles = None
        try:
            subtitles_path = self.generate_subtitles(self.tts_path)
            equalize_subtitles(subtitles_path, 10)
            subtitles = SubtitlesClip(subtitles_path, generator)
            subtitles.set_pos(("center", "center"))
        except Exception as e:
            warning(f"Failed to generate subtitles, continuing without subtitles: {e}")

        audio_layers = [tts_clip.set_fps(44100)]
        song = self._pick_song()
        if song:
            audio_layers.append(AudioFileClip(song).set_fps(44100).fx(afx.volumex, 0.1))
        else:
            info(" => No Songs/ folder or files: rendering without background music.")

        final_clip = final_clip.set_audio(CompositeAudioClip(audio_layers))
        final_clip = final_clip.set_duration(tts_clip.duration)

        if subtitles is not None:
            final_clip = CompositeVideoClip([final_clip, subtitles])

        final_clip.write_videofile(out_path, threads=get_threads())
        return out_path

    # ---------------------------------------------------------------- driver

    def make_draft(
        self,
        out_dir: str,
        tts_instance=None,
        voice_file: Optional[str] = None,
        script_only: bool = False,
    ) -> str:
        """
        Produces one draft: a notes file (script, caption, checks) and, unless
        script_only is set, an mp4 next to it.

        Args:
            out_dir (str): Folder for the draft (created if missing).
            tts_instance: TTS object for the voice-over (ignored with voice_file).
            voice_file (str | None): Own voice-over recording to use instead of TTS.
            script_only (bool): Only write the script/caption notes.

        Returns:
            path (str): The mp4 path, or the notes path when script_only.
        """
        if not script_only and voice_file is None and tts_instance is None:
            raise ValueError("Pass a TTS instance, a voice_file, or use script_only.")
        if voice_file is not None and not os.path.isfile(voice_file):
            raise FileNotFoundError(f"Voice file not found: {voice_file}")

        os.makedirs(out_dir, exist_ok=True)
        stem = f"{self.product_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        self.generate_script()
        self.generate_caption()

        notes_path = os.path.join(out_dir, f"{stem}.txt")
        checks = self.script_problems + getattr(self, "caption_problems", [])

        mp4_path = None
        if not script_only:
            self.load_images()
            if voice_file is not None:
                self.tts_path = os.path.abspath(voice_file)
            else:
                self.generate_script_to_speech(tts_instance)
            built = self.combine()
            mp4_path = os.path.join(out_dir, f"{stem}.mp4")
            shutil.move(built, mp4_path)

        with open(notes_path, "w", encoding="utf-8") as file:
            file.write(f"PRODUCT: {self.product_name}\n\n")
            file.write(f"SCRIPT:\n{self.script}\n\n")
            file.write(f"CAPTION:\n{self.caption}\n\n")
            file.write("CHECKS:\n")
            file.write("\n".join(f"- {c}" for c in checks) if checks else "- OK (no problems found)")
            file.write("\n")
            if self.images:
                file.write("\nIMAGES:\n" + "\n".join(f"- {os.path.basename(i)}" for i in self.images) + "\n")

        success(f"Draft ready: {mp4_path or notes_path}")
        return mp4_path or notes_path
