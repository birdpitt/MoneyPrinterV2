import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def _stub_module(name: str, **attrs) -> None:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    module.__all__ = list(attrs.keys())
    sys.modules.setdefault(name, module)


_stub_module("kittentts", KittenTTS=object)
_stub_module("soundfile")
_stub_module("classes.Tts", TTS=object)
_stub_module("ollama", Client=object)
_stub_module("assemblyai")
_stub_module("moviepy")
_stub_module("moviepy.editor")
_stub_module("moviepy.video")
_stub_module("moviepy.video.fx")
_stub_module("moviepy.video.fx.all", crop=lambda *a, **k: None)
_stub_module("moviepy.video.tools")
_stub_module("moviepy.video.tools.subtitles", SubtitlesClip=object)
_stub_module("moviepy.config", change_settings=lambda *a, **k: None)
_stub_module("selenium_firefox")
_stub_module("selenium", webdriver=types.SimpleNamespace(Firefox=object))
_stub_module("selenium.webdriver", Firefox=object)
_stub_module("selenium.webdriver.common")
_stub_module("selenium.webdriver.common.by", By=object)
_stub_module("selenium.webdriver.firefox")
_stub_module("selenium.webdriver.firefox.service", Service=object)
_stub_module("selenium.webdriver.firefox.options", Options=object)
_stub_module("webdriver_manager")
_stub_module("webdriver_manager.firefox", GeckoDriverManager=object)

for _stubbed in ("classes.YouTube", "classes.CowayShort", "llm_provider"):
    sys.modules.pop(_stubbed, None)

with patch("config.get_imagemagick_path", return_value="/usr/bin/convert"):
    from classes.CowayShort import (
        CowayShort,
        extract_numbers,
        find_section,
        parse_factsheet,
    )


FACTSHEET = """# Model X

- หมวด: [เครื่องกรองน้ำ / เครื่องฟอกอากาศ / อื่นๆ]
- อัปเดตล่าสุด: 2026-11-28

## จุดเด่น (3-5 ข้อ)
1. ใช้งานง่าย
2. ไส้กรอง 3 ขั้นตอน
3.

## สเปกหลัก
- ความจุถัง 5 ลิตร

## ราคา / โปรที่ใช้ได้
- ราคา: 12,900 บาท
- โปร: [วันหมดอายุ]

## ห้ามพูด
- รักษาโรค
- ดีที่สุดในโลก
-
"""


def _make_short(tmp: str, factsheet: str = FACTSHEET) -> CowayShort:
    product_dir = os.path.join(tmp, "model-x")
    os.makedirs(os.path.join(product_dir, "images"))
    with open(os.path.join(product_dir, "factsheet.md"), "w", encoding="utf-8") as f:
        f.write(factsheet)
    return CowayShort(product_dir)


class ParseFactsheetTests(unittest.TestCase):
    def test_drops_markers_empty_items_and_placeholders(self) -> None:
        sections = parse_factsheet(FACTSHEET)

        self.assertEqual(
            find_section(sections, "จุดเด่น"), ["ใช้งานง่าย", "ไส้กรอง 3 ขั้นตอน"]
        )
        self.assertEqual(find_section(sections, "ห้ามพูด"), ["รักษาโรค", "ดีที่สุดในโลก"])
        # "- โปร: [วันหมดอายุ]" is an untouched template field
        self.assertEqual(find_section(sections, "ราคา"), ["ราคา: 12,900 บาท"])
        # "- หมวด: [..]" placeholder is dropped even though it is before any "##"
        self.assertNotIn("หมวด", " ".join(sections.get("__title__", [])))

    def test_extract_numbers_ignores_thousands_separator(self) -> None:
        self.assertEqual(extract_numbers("ราคา 12,900 บาท ถัง 5.5 ลิตร"), {"12900", "5.5"})


class CowayShortTests(unittest.TestCase):
    def test_requires_factsheet_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                CowayShort(tmp)

    def test_requires_highlights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                _make_short(tmp, "# Model X\n\n## จุดเด่น\n1.\n")

    def test_check_text_flags_forbidden_phrase_and_unknown_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            short = _make_short(tmp)

            self.assertEqual(short.check_text("ใช้งานง่าย ราคา 12,900 บาท ถัง 5 ลิตร"), [])

            problems = short.check_text("เครื่องนี้รักษาโรคได้ ลดเหลือ 9,900 บาท")
            self.assertEqual(len(problems), 2)
            self.assertIn("รักษาโรค", problems[0])
            self.assertIn("9900", problems[1])

            self.assertEqual(short.check_text("   "), ["empty output"])

    @patch("classes.CowayShort.get_script_sentence_length", return_value=4)
    @patch("classes.CowayShort.get_verbose", return_value=False)
    def test_generate_script_retries_with_feedback_until_clean(self, *_mocks) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            short = _make_short(tmp)
            replies = iter(["รักษาโรคได้ 99 บาท", "ใช้งานง่าย ราคา 12,900 บาท"])
            prompts = []

            def fake_llm(prompt, model_name=None):
                prompts.append(prompt)
                return next(replies)

            short.generate_response = fake_llm

            script = short.generate_script()

            self.assertEqual(script, "ใช้งานง่าย ราคา 12,900 บาท")
            self.assertEqual(short.script_problems, [])
            self.assertEqual(len(prompts), 2)
            self.assertIn("previous attempt had these problems", prompts[1])
            # The fact sheet is the grounding source in every prompt
            self.assertIn("ไส้กรอง 3 ขั้นตอน", prompts[0])

    @patch("classes.CowayShort.get_script_sentence_length", return_value=4)
    @patch("classes.CowayShort.get_verbose", return_value=False)
    def test_generate_script_keeps_problems_after_last_attempt(self, *_mocks) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            short = _make_short(tmp)
            short.generate_response = lambda prompt, model_name=None: "ดีที่สุดในโลก"

            short.generate_script(max_attempts=2)

            self.assertEqual(len(short.script_problems), 1)

    @patch("classes.CowayShort.get_script_sentence_length", return_value=4)
    @patch("classes.CowayShort.get_verbose", return_value=False)
    def test_script_only_draft_writes_notes_without_media(self, *_mocks) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            short = _make_short(tmp)
            short.generate_response = lambda prompt, model_name=None: "ใช้งานง่าย"
            out_dir = os.path.join(tmp, "draft")

            path = short.make_draft(out_dir=out_dir, script_only=True)

            self.assertTrue(path.endswith(".txt"))
            with open(path, encoding="utf-8") as f:
                notes = f.read()
            self.assertIn("SCRIPT:\nใช้งานง่าย", notes)
            self.assertIn("OK (no problems found)", notes)

    def test_make_draft_needs_a_voice_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            short = _make_short(tmp)
            with self.assertRaises(ValueError):
                short.make_draft(out_dir=os.path.join(tmp, "draft"))

    def test_load_images_filters_and_sorts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            short = _make_short(tmp)
            images_dir = os.path.join(short.product_dir, "images")
            for name in ("b.png", "a.jpg", "notes.txt"):
                open(os.path.join(images_dir, name), "w").close()

            names = [os.path.basename(p) for p in short.load_images()]

            self.assertEqual(names, ["a.jpg", "b.png"])

    def test_thai_marks_survive_text_prepared_for_tts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            short = _make_short(tmp)
            short.script = "เครื่องกรองน้ำ **ใช้งานง่าย** ประหยัดน้ำ!"
            captured = {}

            class FakeTts:
                def synthesize(self, text, path):
                    captured["text"] = text

            with patch("classes.CowayShort.ROOT_DIR", tmp):
                short.generate_script_to_speech(FakeTts())

            self.assertEqual(captured["text"], "เครื่องกรองน้ำ ใช้งานง่าย ประหยัดน้ำ!")


if __name__ == "__main__":
    unittest.main()
