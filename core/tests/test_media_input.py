"""Tests for pictures and clips that come into BUIA: agent/mediain.py (what a file may be, frames, joins) with the real ffmpeg, and the routes and
chat turns of agent/agent.py that use it (/api/inputs, /api/sources, attachments, the source of the Image and Video panels and of the tools).

They need fastapi and httpx for the routes and ffmpeg (the imageio-ffmpeg wheel) for everything else, and skip without them.
From core:  python -m unittest discover -s tests
"""
import importlib.util
import os
import struct
import subprocess  # nosec B404
import sys
import tempfile
import types
import unittest
import zlib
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


def grey_png(width, height) -> bytes:
    """A black picture of exactly width x height pixels, written by hand (8-bit grey, deflated: a few KB however large), so a size limit can be tried without ffmpeg."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    z = zlib.compressobj(9)
    body = b"".join(z.compress(bytes(width + 1)) for _ in range(height)) + z.flush()  # each row: filter byte 0, then width black pixels
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)) + chunk(b"IDAT", body) + chunk(b"IEND", b"")


def plain_clip(seconds) -> bytes:
    """A 16x16 grey webm of exactly this many seconds (one frame per second): cheap even when it is ten minutes long."""
    with tempfile.TemporaryDirectory() as d:
        target = os.path.join(d, "clip.webm")
        ffmpeg("-f", "lavfi", "-i", f"color=c=gray:s=16x16:r=1:d={seconds}", "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-deadline", "realtime", "-cpu-used", "8", target)
        return Path(target).read_bytes()


def three_bands() -> bytes:
    """A 160x40 picture: 40 black columns, 80 mid-grey ones, 40 white ones."""
    row = bytes([0]) * 40 + bytes([128]) * 80 + bytes([255]) * 40
    return ffmpeg("-f", "rawvideo", "-pix_fmt", "gray", "-s", "160x40", "-i", "-", "-frames:v", "1", "-c:v", "png", "-f", "image2", "-", stdin=row * 40)


def top_row(png: bytes, width: int) -> bytes:
    """The grey levels of the first row of a picture that is `width` pixels wide."""
    return ffmpeg("-i", "-", "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", "-", stdin=png)[:width]


def rgb_of(png: bytes) -> bytes:
    return ffmpeg("-i", "-", "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-", stdin=png)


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

    def test_riff_files_that_are_not_webp_are_not_pictures(self):
        self.assertIsNone(mediain.sniff(b"RIFF\0\0\0\0WAVEfmt "))  # a sound
        self.assertIsNone(mediain.sniff(b"RIFF\0\0\0\0AVI LIST"))  # an AVI clip
        self.assertIsNone(mediain.sniff(b"\0\0\0\0\0\0\0\0WEBP"))  # WEBP where a RIFF file has it, but not a RIFF file

    def test_a_quicktime_file_is_told_from_an_mp4_by_its_brand_whatever_follows(self):
        self.assertEqual(mediain.sniff(b"\0\0\0\x14ftypqt  \0\0\0\0moov"), "mov")  # real files go on after the brand
        self.assertEqual(mediain.sniff(b"\0\0\0\x18ftypisom\0\0\x02\0isomiso2"), "mp4")

    def test_a_data_url_is_the_mime_type_and_the_base64_of_the_bytes(self):
        self.assertEqual(mediain.data_url(b"abc", "image/png"), "data:image/png;base64,YWJj")

    def test_names_and_fit(self):
        self.assertTrue(mediain.NAME_RE.fullmatch("20261212-101010-cat-0123456789abcdef.webm"))
        for bad in ("../20261212-101010-cat.png", "20261212-101010-cat.svg", "cat.png", "20261212-101010-a/b.png"):
            self.assertFalse(mediain.NAME_RE.fullmatch(bad), bad)


class ShotSizeTests(unittest.TestCase):
    def shot(self, raw, ext, longest):
        return mediain.describe(mediain.sample_jpegs(raw, ext, 1, longest)[0][1])[1]

    def test_a_shot_keeps_its_shape_is_even_and_is_never_larger(self):
        for size, longest, want in (("1920x1080", 768, (768, 432)), ("100x51", 768, (100, 52))):
            info = self.shot(picture("png", size), "png", longest)
            self.assertEqual((info["width"], info["height"]), want, size)

    def test_a_very_long_picture_keeps_at_least_two_pixels_on_its_short_side(self):
        for size, want in (("2000x10", (100, 2)), ("10x2000", (2, 100))):
            (_, jpg), = mediain.sample_jpegs(picture("png", size), "png", 1, 100)
            at = jpg.index(b"\xff\xc0") + 5  # the frame header holds height, then width (describe() cannot read a one-digit side)
            height, width = struct.unpack(">HH", jpg[at:at + 4])
            self.assertEqual((width, height), want, size)  # without the floor of 2 a side would round to 0, which ffmpeg takes as "unchanged"

    def test_a_photo_stored_on_its_side_is_not_stretched(self):
        jpg = picture("jpg", "80x40")
        # an EXIF block holding one tag, orientation 6 (show the stored picture turned by 90 degrees), right after the start marker
        exif = b"Exif\0\0MM\0*" + struct.pack(">IHHHIHHI", 8, 1, 0x0112, 3, 1, 6, 0, 0)
        info = self.shot(jpg[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + jpg[2:], "jpg", 768)
        self.assertEqual((info["width"], info["height"]), (40, 80))

    def test_a_clip_filmed_upright_is_measured_shown_and_joined_upright(self):
        with tempfile.TemporaryDirectory() as d:
            flat, turned = os.path.join(d, "flat.mp4"), os.path.join(d, "turned.mp4")
            Path(flat).write_bytes(grey_clip([0, 50, 100, 150], "mp4"))  # 64x48
            ffmpeg("-display_rotation", "90", "-i", flat, "-c", "copy", turned)
            clip = Path(turned).read_bytes()
        info = mediain.describe(clip)[1]
        self.assertEqual((info["width"], info["height"]), (48, 64))
        shot = self.shot(clip, "mp4", 32)
        self.assertEqual((shot["width"], shot["height"]), (24, 32))
        joined = mediain.describe(mediain.join_videos(clip, "mp4", grey_clip([150, 200], size=(48, 64)), "webm"))[1]
        self.assertEqual((joined["width"], joined["height"]), (48, 64))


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


class LimitTests(unittest.TestCase):
    """Each limit holds exactly: what is at it is taken, one over is refused with the message that names it."""

    def message(self, raw):
        try:
            mediain.describe(raw)
        except mediain.MediaError as e:
            return str(e)
        return ""

    def test_a_picture_may_be_25_mb_and_a_video_100_mb(self):
        for head, kind, size in ((b"\x89PNG\r\n\x1a\n", "image", 25_000_000), (b"\0\0\0\x18ftypisom", "video", 100_000_000)):
            with self.subTest(kind=kind):
                self.assertNotIn("at most", self.message(head + bytes(size - len(head))))  # too big is not what is wrong with it (it is not a picture at all)
                self.assertIn(f"{kind} can be at most {size // 1_000_000} MB", self.message(head + bytes(size + 1 - len(head))))

    def test_a_picture_may_have_40_megapixels(self):
        self.assertEqual(mediain.describe(grey_png(8000, 5000))[1]["width"], 8000)
        with self.assertRaisesRegex(mediain.MediaError, "larger than 40 megapixels"):
            mediain.describe(grey_png(8001, 5000))  # 40,005,000 pixels, though 8001 + 5000 is a small number

    def test_a_clip_may_run_ten_minutes(self):
        self.assertAlmostEqual(mediain.describe(plain_clip(600))[1]["duration"], 600.0, places=1)
        with self.assertRaisesRegex(mediain.MediaError, "longer than 10 minutes"):
            mediain.describe(plain_clip(601))

    def test_a_clip_of_more_than_a_minute_is_measured_in_seconds(self):
        self.assertAlmostEqual(mediain.describe(plain_clip(65))[1]["duration"], 65.0, places=1)

    def test_hours_minutes_and_seconds_of_a_header_add_up(self):
        # nothing over ten minutes gets through describe(), so the hour can only be seen here
        self.assertEqual(mediain._seconds(mediain._DURATION.search("  Duration: 01:02:03.50, start: 0.000000")), 3723.5)


class HeaderTests(unittest.TestCase):
    """What info() makes of the text ffmpeg prints about a file, for the cases a real clip does not make easy."""

    def info_from(self, *prints):
        answers = iter(prints)

        def run(_self, args, ok_codes=(0,)):  # the n-th ffmpeg run prints the n-th text
            return types.SimpleNamespace(returncode=0, stdout=b"", stderr=next(answers).encode())
        with patch.object(mediain.Work, "run", run), mediain.Work(b"", "webm") as w:
            return w.info()

    def header(self, duration="00:01:05.50", rate="30 fps, 30 tbr"):
        return f"Input #0, matroska,webm, from 'in.bin':\n  Duration: {duration}, start: 0.000000, bitrate: N/A\n  Stream #0:0: Video: vp9, yuv420p, 64x48, {rate}, 1k tbn\n"

    def test_the_header_gives_length_and_frame_rate(self):
        info = self.info_from(self.header())
        self.assertEqual((info["duration"], info["fps"], info["width"], info["height"]), (65.5, 30.0, 64, 48))

    def test_a_header_without_a_frame_rate_leaves_it_empty(self):
        self.assertIsNone(self.info_from(self.header(rate="1k tbr"))["fps"])

    def test_a_header_without_a_length_is_read_to_the_end_and_the_last_time_counts(self):
        counter = "frame=  4 time=00:00:00.50 bitrate=N/A\nframe=  8 time=00:00:01.00 bitrate=N/A\nframe= 20 time=00:00:02.50 bitrate=N/A\n"
        self.assertEqual(self.info_from(self.header(duration="N/A"), counter)["duration"], 2.5)

    def test_a_real_clip_written_to_a_pipe_has_no_length_in_its_header(self):
        raw = b"".join(bytes([lv]) * (64 * 48) for lv in (0, 40, 80, 120, 160, 200, 220, 250))
        piped = ffmpeg("-f", "rawvideo", "-pix_fmt", "gray", "-s", "64x48", "-r", "8", "-i", "-", "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-f", "webm", "-", stdin=raw)
        self.assertAlmostEqual(mediain.describe(piped)[1]["duration"], 1.0, delta=0.2)

    def test_a_clip_whose_length_cannot_be_found_is_refused(self):
        with self.assertRaisesRegex(mediain.MediaError, "length of this video could not be read"):
            self.info_from(self.header(duration="N/A"), "no counter printed\n")
        with self.assertRaisesRegex(mediain.MediaError, "length of this video could not be read"):
            self.info_from(self.header(duration="00:00:00.00"))  # a clip of no length has no frame to give


class FailureTests(unittest.TestCase):
    """When ffmpeg fails, the user is told why in one line."""

    def refusal(self, stderr: bytes, ext="png"):
        done = types.SimpleNamespace(returncode=2, stdout=b"", stderr=stderr)
        with patch.object(mediain.subprocess, "run", return_value=done), mediain.Work(b"x", ext) as w:
            with self.assertRaises(mediain.MediaError) as e:
                w.run(["-i", "in.bin"])
        return str(e.exception)

    def test_the_last_line_of_what_ffmpeg_said_is_the_reason(self):
        self.assertEqual(self.refusal(b"first\nsecond\nthe real reason\n"), "the file could not be read as image: the real reason")
        self.assertEqual(self.refusal(b"in.bin: no\n", "webm"), "the file could not be read as video: in.bin: no")

    def test_silence_is_an_unknown_error_and_a_long_line_is_cut_at_200_characters(self):
        self.assertEqual(self.refusal(b""), "the file could not be read as image: unknown error")
        self.assertEqual(self.refusal(b"x" * 300), "the file could not be read as image: " + "x" * 200)

    def test_a_picture_that_ffmpeg_cannot_decode_is_refused_with_a_message(self):
        with self.assertRaisesRegex(mediain.MediaError, r"^the file could not be read as image: [^\n]+$"):
            mediain.frame_png(b"\x89PNG\r\n\x1a\n" + b"garbage" * 10, "png", "first", (8, 8))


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

    def test_a_frame_cut_to_fit_shows_the_middle_and_one_just_scaled_shows_everything(self):
        wide = three_bands()
        self.assertTrue(all(abs(v - 128) <= 3 for v in top_row(mediain.frame_png(wide, "png", "first", (64, 64)), 64)))  # the black and white ends are cut off
        with mediain.Work(wide, "png") as w:
            row = top_row(w.frame("first", "png", (64, 64)), 64)  # not cover: the whole picture, squeezed to the size
        self.assertLess(row[0], 10)
        self.assertGreater(row[-1], 245)

    def test_a_picture_at_its_own_size_comes_back_unchanged(self):
        src = picture("png", "80x60")
        self.assertEqual(rgb_of(mediain.frame_png(src, "png", "first", (80, 60))), rgb_of(src))  # a png is not squeezed through a lossy colour format

    def test_a_time_after_the_end_of_a_clip_has_no_frame(self):
        with self.assertRaisesRegex(mediain.MediaError, "no frame could be read at that point"):
            mediain.frame_png(self.clip, "webm", 100.0, (16, 16))

    def test_an_empty_frame_file_is_no_frame(self):
        def run(work, args, ok_codes=(0,)):
            (work.dir / "out.png").write_bytes(b"")  # ffmpeg left an empty file
            return types.SimpleNamespace(returncode=0, stdout=b"", stderr=b"")
        with patch.object(mediain.Work, "run", run), mediain.Work(picture("png"), "png") as w:
            with self.assertRaisesRegex(mediain.MediaError, "no frame could be read at that point"):
                w.frame("first", "png")

    def test_each_shot_of_a_clip_comes_from_the_moment_it_is_labelled_with(self):
        early, late = mediain.sample_jpegs(self.clip, "webm", 2, 32)
        self.assertEqual((early[0], late[0]), (0.25, 0.75))
        self.assertTrue(60 < grey_of(early[1]) < 110)  # a quarter of the way: the clip is still dark
        self.assertGreater(grey_of(late[1]), 200)  # three quarters: nearly white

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

    def test_a_clip_of_odd_size_is_joined_at_the_even_size_below_it(self):
        a, b = grey_clip([0, 50, 100, 150], size=(63, 47)), grey_clip([150, 200, 250], "mp4", size=(32, 24))
        info = mediain.describe(mediain.join_videos(a, "webm", b, "mp4"))[1]
        self.assertEqual((info["width"], info["height"]), (62, 46))  # yuv420p needs both even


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
