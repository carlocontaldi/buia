"""Tests for pictures and clips that come into BUIA: agent/mediain.py (what a file may be, frames, joins) with the real ffmpeg, and the routes and
chat turns of agent/agent.py that use it (/api/inputs, /api/sources, attachments, the source of the Image and Video panels and of the tools).

They need fastapi and httpx for the routes and ffmpeg (the imageio-ffmpeg wheel) for everything else, and skip without them.
From core:  python -m unittest discover -s tests
"""
import importlib.util
import os
import subprocess  # nosec B404
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

AGENT_DIR = Path(__file__).resolve().parents[1] / "agent"
if AGENT_DIR.is_dir():
    sys.path.insert(0, str(AGENT_DIR))
import mediain  # noqa: E402

TEST_VALUE = "test"  # the password of the throwaway agent these tests start

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([FFMPEG, "-version"], capture_output=True, check=True)  # nosec B603  # nosemgrep: dangerous-subprocess-use-audit (the wheel's ffmpeg)
except Exception:  # the wheel is not installed, or has no binary for this platform
    raise unittest.SkipTest("imageio-ffmpeg is not installed here; run these tests in the agent container") from None


def ffmpeg(*args: str, stdin: bytes | None = None) -> bytes:
    # the wheel's ffmpeg with arguments made by these tests, no shell
    return subprocess.run([FFMPEG, "-loglevel", "error", "-y", *args], input=stdin, capture_output=True, check=True).stdout  # nosec B603  # nosemgrep: dangerous-subprocess-use-audit


def grey_clip(levels, ext="webm", size=(64, 48), fps=8) -> bytes:
    """A clip whose frame n is a flat grey of levels[n]: the first byte of a frame says which frame it is."""
    raw = b"".join(bytes([lv]) * (size[0] * size[1]) for lv in levels)
    codec = ["-c:v", "libvpx-vp9", "-lossless", "1"] if ext == "webm" else ["-c:v", "libx264", "-qp", "0"]
    out = {"webm": "webm", "mp4": "mp4", "mov": "mov"}[ext]
    with tempfile.TemporaryDirectory() as d:
        target = os.path.join(d, "clip." + out)
        ffmpeg("-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", *codec, "-pix_fmt", "yuv444p" if ext != "webm" else "yuv420p", target, stdin=raw)
        return Path(target).read_bytes()


def grey_of(png: bytes) -> int:
    """The grey level of a (flat grey) picture."""
    return ffmpeg("-i", "-", "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", "-", stdin=png)[0]


def picture(ext="png", size="80x60") -> bytes:
    return ffmpeg("-f", "lavfi", "-i", f"testsrc=size={size}:rate=1:duration=1", "-frames:v", "1", "-f", {"png": "image2", "jpg": "image2"}[ext],
                  "-c:v", {"png": "png", "jpg": "mjpeg"}[ext], "-")


class SniffTests(unittest.TestCase):
    def test_the_first_bytes_decide_not_the_name(self):
        self.assertEqual(mediain.sniff(b"\x89PNG\r\n\x1a\n" + b"x" * 8), "png")
        self.assertEqual(mediain.sniff(b"\xff\xd8\xff\xe0" + b"x" * 8), "jpg")
        self.assertEqual(mediain.sniff(b"RIFF\0\0\0\0WEBPVP8 "), "webp")
        self.assertEqual(mediain.sniff(b"GIF89a" + b"x" * 8), "gif")
        self.assertEqual(mediain.sniff(b"\x1a\x45\xdf\xa3" + b"\x42\x82\x84webm"), "webm")
        self.assertIsNone(mediain.sniff(b"\x1a\x45\xdf\xa3" + b"\x42\x82\x88matroska"))  # browsers do not play Matroska files
        self.assertEqual(mediain.sniff(b"\0\0\0\x18ftypisom"), "mp4")
        self.assertEqual(mediain.sniff(b"\0\0\0\x14ftypqt  "), "mov")
        for text in (b"#EXTM3U\n#EXT-X-VERSION:3\nfile:///etc/passwd", b"ffconcat version 1.0\nfile /etc/passwd", b"<svg xmlns='http://www.w3.org/2000/svg'/>", b""):
            self.assertIsNone(mediain.sniff(text))  # playlists and scripts that make ffmpeg open other files or addresses never reach it

    def test_names_and_fit(self):
        self.assertTrue(mediain.NAME_RE.fullmatch("20261212-101010-cat-0123456789abcdef.webm"))
        for bad in ("../20261212-101010-cat.png", "20261212-101010-cat.svg", "cat.png", "20261212-101010-a/b.png"):
            self.assertFalse(mediain.NAME_RE.fullmatch(bad), bad)
        self.assertEqual(mediain.fit(1920, 1080, 768), (768, 432))
        self.assertEqual(mediain.fit(100, 51, 768), (100, 52))  # never larger, always even


class DescribeTests(unittest.TestCase):
    def test_pictures_and_clips_are_measured(self):
        ext, info = mediain.describe(picture("png"))
        self.assertEqual((ext, info["kind"], info["width"], info["height"], info["duration"]), ("png", "image", 80, 60, None))
        self.assertEqual(mediain.describe(picture("jpg"))[0], "jpg")
        ext, info = mediain.describe(grey_clip([0, 40, 80, 120, 160, 200, 220, 250]))
        self.assertEqual((ext, info["width"], info["height"], info["fps"]), ("webm", 64, 48, 8.0))
        self.assertAlmostEqual(info["duration"], 1.0, places=1)
        self.assertEqual(mediain.describe(grey_clip([10, 20, 30, 40], "mp4"))[0], "mp4")

    def test_a_file_that_is_not_a_picture_is_refused_with_a_message(self):
        for raw in (b"hello", b"\x89PNG\r\n\x1a\n" + b"garbage" * 10, b"\0\0\0\x18ftypisom" + b"\0" * 40):
            with self.assertRaises(mediain.MediaError):
                mediain.describe(raw)

    def test_size_limits_follow_the_kind(self):
        big = b"\x89PNG\r\n\x1a\n" + b"\0" * mediain.MAX_BYTES["image"]
        with self.assertRaisesRegex(mediain.MediaError, "at most 25 MB"):
            mediain.describe(big)


class CommandLineTests(unittest.TestCase):
    def test_ffmpeg_only_opens_files_and_its_command_line_holds_no_path_of_ours(self):
        seen = []
        real = subprocess.run

        def spy(cmd, **kw):
            seen.append((cmd, kw))
            return real(cmd, **kw)
        clip = grey_clip([0, 100, 200])  # made before the spy: subprocess.run is one function for the whole process
        with patch.object(mediain.subprocess, "run", spy):
            mediain.sample_jpegs(clip, "webm", 2, 32)
        self.assertGreater(len(seen), 2)
        for cmd, kw in seen:
            i = cmd.index("-protocol_whitelist")
            self.assertEqual(cmd[i + 1], "file")  # no http, no concat, no playlists
            self.assertIn("-f", cmd)  # the reader is named, so it is not guessed from the content
            self.assertTrue(all("/" not in a and "\\" not in a for a in cmd[1:]), cmd)  # file names are relative ones inside the private folder
            self.assertTrue(os.path.realpath(kw["cwd"]).startswith(os.path.realpath(tempfile.gettempdir())))  # resolved: the Windows runner's temp folder has a short alias


class FrameTests(unittest.TestCase):
    LEVELS = [0, 40, 80, 120, 160, 200, 220, 250]

    @classmethod
    def setUpClass(cls):
        cls.clip = grey_clip(cls.LEVELS)

    def test_first_last_and_a_time(self):
        size = (32, 24)
        self.assertLess(grey_of(mediain.frame_png(self.clip, "webm", "first", size)), 20)
        self.assertGreater(grey_of(mediain.frame_png(self.clip, "webm", "last", size)), 230)  # the last frame, not a middle one
        self.assertTrue(100 < grey_of(mediain.frame_png(self.clip, "webm", 0.5, size)) < 200)

    def test_a_clip_shorter_than_the_last_second_still_has_a_last_frame(self):
        short = grey_clip([10, 200], "mp4")
        self.assertGreater(grey_of(mediain.frame_png(short, "mp4", "last", (16, 16))), 150)

    def test_a_frame_fills_the_size_and_crops(self):
        png = mediain.frame_png(picture("png", "160x40"), "png", "first", (64, 64))
        ext, info = mediain.describe(png)
        self.assertEqual((ext, info["width"], info["height"]), ("png", 64, 64))

    def test_samples_are_spread_over_a_clip_and_are_jpegs(self):
        shots = mediain.sample_jpegs(self.clip, "webm", 4, 32)
        self.assertEqual(len(shots), 4)
        self.assertEqual([t for t, _ in shots], [0.12, 0.38, 0.62, 0.88])
        self.assertTrue(all(jpg.startswith(b"\xff\xd8\xff") for _, jpg in shots))
        self.assertEqual(len(mediain.sample_jpegs(picture("png", "300x100"), "png", 4, 64)), 1)  # a picture is one shot, however many are asked for
        self.assertEqual(mediain.describe(mediain.sample_jpegs(picture("png", "300x100"), "png", 1, 64)[0][1])[1]["width"], 64)


class JoinTests(unittest.TestCase):
    def test_the_second_clip_follows_the_first_without_repeating_the_shared_frame(self):
        a, b = grey_clip([0, 50, 100, 150]), grey_clip([150, 200, 250], "mp4", size=(32, 24))
        joined = mediain.join_videos(a, "webm", b, "mp4")
        ext, info = mediain.describe(joined)
        self.assertEqual((ext, info["width"], info["height"], info["fps"]), ("webm", 64, 48, 8.0))
        self.assertAlmostEqual(info["duration"], 6 / 8, places=1)  # 4 + 3 frames - the repeated one
        self.assertGreater(grey_of(mediain.frame_png(joined, "webm", "last", (16, 16))), 200)


@unittest.skipUnless(importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"), "fastapi and httpx are not installed here")
class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["BUIA_PASSWORD"] = TEST_VALUE
        import agent
        from fastapi.testclient import TestClient
        from buia_test_support import configure_agent_data
        configure_agent_data(agent)
        cls.agent = agent
        cls.client = TestClient(agent.app, base_url="http://localhost")  # test host is loopback; DevSkim: ignore DS162092
        if cls.client.post("/api/login", json={"password": TEST_VALUE}).status_code != 200:
            raise RuntimeError("test login failed")

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def setUp(self):
        import shutil
        for d in (self.agent.INPUTS, self.agent.GENERATED, self.agent.CHATS):
            shutil.rmtree(d, ignore_errors=True)

    def upload(self, raw, name="My Cat.png"):
        return self.client.post("/api/inputs", content=raw, headers={"x-filename": name, "content-type": "application/octet-stream"})

    def test_upload_stores_serves_and_lists(self):
        r = self.upload(picture("png"))
        self.assertEqual(r.status_code, 200, r.text)
        e = r.json()
        self.assertRegex(e["name"], r"^\d{8}-\d{6}-my-cat-[0-9a-f]{16}\.png$")
        self.assertEqual((e["kind"], e["mime"], e["width"], e["height"], e["url"]), ("image", "image/png", 80, 60, "/api/inputs/" + e["name"]))
        got = self.client.get(e["url"])
        self.assertEqual((got.status_code, got.headers["content-type"], got.content), (200, "image/png", picture("png")))
        v = self.upload(grey_clip([0, 100, 200, 250]), "clip.webm").json()
        self.assertEqual((v["kind"], v["mime"]), ("video", "video/webm"))
        listed = self.client.get("/api/sources").json()["sources"]
        self.assertEqual({s["name"] for s in listed}, {e["name"], v["name"]})
        self.assertEqual([s["name"] for s in self.client.get("/api/sources", params={"kind": "video"}).json()["sources"]], [v["name"]])
        self.assertEqual(self.client.get("/api/sources", params={"kind": "audio"}).status_code, 422)

    def test_generated_files_are_sources_too(self):
        self.agent.GENERATED.mkdir(parents=True)
        name = "20261212-101010-fox-0123456789abcdef.png"
        (self.agent.GENERATED / name).write_bytes(picture("png"))
        self.assertEqual(self.client.get("/api/sources").json()["sources"], [{"name": name, "url": "/api/media/" + name, "kind": "image", "mime": "image/png", "origin": "generated"}])

    def test_what_is_not_a_picture_or_video_is_refused(self):
        self.assertEqual(self.upload(b"just text").status_code, 400)
        self.assertEqual(self.upload(b"#EXTM3U\nfile:///etc/passwd").status_code, 400)
        self.assertEqual(self.upload(b"\x89PNG\r\n\x1a\n" + b"x" * 100).status_code, 400)
        self.assertFalse(self.agent.INPUTS.exists() and any(self.agent.INPUTS.iterdir()))
        with patch.object(mediain, "MAX_BYTES", {"image": 10, "video": 20}):
            self.assertEqual(self.upload(b"x" * 21).status_code, 413)

    def test_the_size_limit_holds_for_a_body_that_does_not_say_its_length(self):
        def chunks():
            for _ in range(5):
                yield b"x" * 10
        with patch.object(mediain, "MAX_BYTES", {"image": 20, "video": 30}):
            self.assertEqual(self.client.post("/api/inputs", content=chunks()).status_code, 413)  # sent chunked: no Content-Length to check

    def test_inputs_are_not_served_by_guessable_paths(self):
        for path in ("/api/inputs/..%2Fchats%2Fx.png", "/api/inputs/20261212-101010-cat-0123456789abcdef.png", "/api/inputs/notes.md"):
            self.assertEqual(self.client.get(path).status_code, 404, path)

    def test_login_is_needed(self):
        from fastapi.testclient import TestClient
        with TestClient(self.agent.app, base_url="http://localhost") as anon:  # test host is loopback; DevSkim: ignore DS162092
            self.assertEqual(anon.post("/api/inputs", content=b"x").status_code, 401)
            self.assertEqual(anon.get("/api/sources").status_code, 401)
            self.assertEqual(anon.get("/api/inputs/20261212-101010-cat-0123456789abcdef.png").status_code, 401)
