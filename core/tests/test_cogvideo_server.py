"""Tests for cogvideo/server.py (standard library only, no GPU: generate.py is replaced by a fake).

Run from core:  python -m unittest discover -s tests
"""
import base64
import importlib.util
import json
import socket
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
import zlib
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("cogvideo_server", Path(__file__).resolve().parents[1] / "cogvideo" / "server.py")
server = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server)
GSPEC = importlib.util.spec_from_file_location("cogvideo_generate", Path(__file__).resolve().parents[1] / "cogvideo" / "generate.py")
generate = importlib.util.module_from_spec(GSPEC)
GSPEC.loader.exec_module(generate)  # imports only the standard library at the top: torch and diffusers load inside the job


def png(width=720, height=480):
    """A real png of this size, built with the standard library."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\x00" + b"\x10\x20\x30" * width for _ in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def b64(raw):
    return base64.b64encode(raw).decode("ascii")


class UnidentifiedImageError(OSError):
    pass


class FakePicture:
    format = "PNG"

    def __init__(self, size, mode="RGBA"):
        self.size, self.mode = size, mode

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def load(self):
        pass

    def convert(self, mode):
        return FakePicture(self.size, mode)


def open_picture(file):
    raw = file.read()
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise UnidentifiedImageError("cannot identify image file")
    return FakePicture(struct.unpack(">II", raw[16:24]))  # width and height, from the header


# Pillow comes with diffusers, so only the cogvideo image has it: this stands in for what load_image uses of it.
FAKE_PIL = types.SimpleNamespace(Image=types.SimpleNamespace(open=open_picture), UnidentifiedImageError=UnidentifiedImageError)


class FakeGenerate:
    """Stands in for subprocess.Popen(["python", "generate.py", "<job.json>"]): wait() writes the video the job asks for, or an error.
    While it waits on the gate, terminate() ends it like SIGTERM would: return code -15 and no video."""

    def __init__(self, size=None, rc=0, error=None, gate=None, progress=None, video=None):
        self.size, self.rc, self.error, self.gate, self.progress = size, rc, error, gate, progress
        self.video = rc == 0 if video is None else video  # whether wait() leaves a video file; by default only a run that succeeds does
        self.job = None  # the job file as generate.py would have read it
        self.terminated = threading.Event()

    def __call__(self, cmd, *args, **kwargs):
        job = self.job = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
        if self.progress:  # what generate.py's report() would have written by now
            Path(job["out"] + ".progress").write_text(json.dumps(self.progress), encoding="utf-8")
        return types.SimpleNamespace(wait=self.wait, terminate=self.terminated.set)

    def wait(self):
        if self.gate:
            for _ in range(1000):  # up to 10 s
                if self.gate.is_set() or self.terminated.is_set():
                    break
                time.sleep(0.01)
        if self.terminated.is_set():
            return -15
        out = Path(self.job["out"])
        if self.video:
            with out.open("wb") as f:
                if self.size:
                    f.truncate(self.size)  # a sparse file: big, but free
                else:
                    f.write(b"webm:" + self.job["prompt"].encode())
        if self.error:
            Path(str(out) + ".error").write_text(self.error, encoding="utf-8")
        return self.rc


class CheckTests(unittest.TestCase):
    def test_job_paths_reject_ids_that_could_escape_the_temp_directory(self):
        for jid in ("../outside", "A" * 32, "x" * 33):
            with self.subTest(jid=jid), self.assertRaisesRegex(ValueError, "job id"):
                server.job_path(jid, ".webm")

    def test_job_paths_reject_unexpected_suffixes(self):
        with self.assertRaisesRegex(ValueError, "suffix"):
            server.job_path("a" * 32, ".webm.error")

    def test_valid_request_gets_defaults(self):
        job, why = server.check({"prompt": "  a quiet forest  "})
        self.assertEqual(why, "")
        self.assertEqual((job["prompt"], job["steps"]), ("a quiet forest", server.DEFAULT_STEPS))

    def test_refuses_what_the_model_cannot_make(self):
        for req, word in (({"prompt": "x", "width": 256}, "720x480"), ({"prompt": "x", "output_format": "mp4"}, "webm"),
                          ({"prompt": "x", "sample_params": 5}, "object"), ({"prompt": "x", "sample_params": {"sample_steps": 99}}, "sample_steps"),
                          ({"prompt": "x", "sample_params": {"sample_steps": True}}, "sample_steps")):  # True is an int in Python: not "1 step"
            with self.subTest(req=req):
                job, why = server.check(req)
                self.assertIsNone(job)
                self.assertIn(word, why)

    def test_an_empty_or_non_text_prompt_is_refused(self):
        for req in ({}, {"prompt": None}, {"prompt": ""}, {"prompt": "  \n\t "}, {"prompt": 5}, {"prompt": ["x"]}):
            with self.subTest(req=req):
                self.assertEqual(server.check(req), (None, "empty prompt"))

    def test_the_fixed_format_is_accepted_when_asked_for_and_nothing_else_is(self):
        job, why = server.check({"prompt": "x", "width": 720, "height": 480, "video_frames": 49, "output_format": "webm"})
        self.assertEqual(why, "")
        for key, value in (("width", 721), ("width", 719), ("height", 481), ("height", 720), ("video_frames", 48), ("video_frames", 50)):
            with self.subTest(key=key, value=value):
                job, why = server.check({"prompt": "x", key: value})
                self.assertIsNone(job)
                self.assertIn(f"{key} was {value}", why)
                self.assertIn("720x480", why)
                self.assertIn("49 frames", why)

    def test_a_seed_must_be_an_integer(self):
        for seed in ("5", 1.5, None, [1], True, False):
            with self.subTest(seed=seed):
                self.assertEqual(server.check({"prompt": "x", "seed": seed}), (None, "seed must be an integer"))

    def test_a_seed_from_zero_up_is_kept(self):
        for seed in (0, 7, 2**32 + 5):
            with self.subTest(seed=seed):
                self.assertEqual(server.check({"prompt": "x", "seed": seed})[0]["seed"], seed)

    def test_a_missing_or_negative_seed_becomes_a_new_random_one_each_time(self):
        for req in ({}, {"seed": -1}, {"seed": -50}):
            with self.subTest(req=req):
                seeds = [server.check({"prompt": "x"} | req)[0]["seed"] for _ in range(30)]
                self.assertTrue(all(isinstance(seed, int) and seed >= 0 for seed in seeds), seeds)
                self.assertEqual(len(set(seeds)), 30, seeds)  # 30 draws from 2**32 values: a repeat would be a one-in-ten-million chance


class ParameterTests(unittest.TestCase):
    def test_negative_prompt_and_guidance_reach_the_job(self):
        job, why = server.check({"prompt": "x", "negative_prompt": "  blurry ", "sample_params": {"sample_steps": 20, "guidance": {"txt_cfg": 4}}})
        self.assertEqual(why, "")
        self.assertEqual((job["negative"], job["guidance"], job["steps"]), ("blurry", 4.0, 20))

    def test_defaults_are_the_model_cards(self):
        job, _ = server.check({"prompt": "x"})
        self.assertEqual((job["negative"], job["guidance"]), ("", 6.0))

    def test_refuses_bad_negative_prompt_and_guidance(self):
        for req, word in (({"negative_prompt": 5}, "negative_prompt"), ({"negative_prompt": "x" * 2001}, "negative_prompt"),
                          ({"sample_params": {"guidance": 6}}, "object"), ({"sample_params": {"guidance": {"txt_cfg": "6"}}}, "txt_cfg"),
                          ({"sample_params": {"guidance": {"txt_cfg": True}}}, "txt_cfg"), ({"sample_params": {"guidance": {"txt_cfg": 0.5}}}, "txt_cfg"),
                          ({"sample_params": {"guidance": {"txt_cfg": 21}}}, "txt_cfg")):
            with self.subTest(req=req):
                job, why = server.check({"prompt": "x"} | req)
                self.assertIsNone(job)
                self.assertIn(word, why)

    def accepted(self, **extra):
        job, why = server.check({"prompt": "x"} | extra)
        self.assertEqual(why, "")
        return job

    def refused(self, word, **extra):
        job, why = server.check({"prompt": "x"} | extra)
        self.assertIsNone(job)
        self.assertIn(word, why)

    def test_steps_run_from_1_to_50_and_default_to_50(self):
        for steps in (1, 25, 50):
            self.assertEqual(self.accepted(sample_params={"sample_steps": steps})["steps"], steps)
        for params in ({}, None, {"guidance": {"txt_cfg": 4}}):
            self.assertEqual(self.accepted(sample_params=params)["steps"], 50)
        self.assertEqual(self.accepted()["steps"], 50)
        for steps in (0, -1, 51, 10.0, "10", None):
            with self.subTest(steps=steps):
                self.refused("sample_steps", sample_params={"sample_steps": steps})

    def test_guidance_runs_from_1_to_20_and_defaults_to_6(self):
        for given, want in ((1, 1.0), (1.0, 1.0), (7.5, 7.5), (20, 20.0), (20.0, 20.0)):
            with self.subTest(given=given):
                self.assertEqual(self.accepted(sample_params={"guidance": {"txt_cfg": given}})["guidance"], want)
        for params in ({}, {"sample_steps": 20}, {"guidance": None}, {"guidance": {}}):
            self.assertEqual(self.accepted(sample_params=params)["guidance"], 6.0)
        for given in (0.99, 20.01, 0, -3, None):
            with self.subTest(given=given):
                self.refused("txt_cfg", sample_params={"guidance": {"txt_cfg": given}})

    def test_a_negative_prompt_may_have_2000_characters(self):
        self.assertEqual(self.accepted(negative_prompt="n" * 2000)["negative"], "n" * 2000)
        self.refused("negative_prompt", negative_prompt="n" * 2001)


class ReportTests(unittest.TestCase):
    def test_report_replaces_the_progress_file_whole(self):
        with tempfile.TemporaryDirectory() as d:
            out = str(Path(d) / "job.webm")
            generate.report(out, "sampling", 3, 50)
            generate.report(out, "decoding")
            self.assertEqual(json.loads(Path(out + ".progress").read_text(encoding="utf-8")), {"phase": "decoding", "step": 0, "steps": 0})
            self.assertEqual([f.name for f in Path(d).iterdir()], ["job.webm.progress"])  # no temp file left behind

    def test_report_never_fails_the_job(self):
        generate.report("/nonexistent-folder/job.webm", "text")

    def test_generate_rejects_output_paths_outside_its_job_temp_directory(self):
        with tempfile.TemporaryDirectory() as d, patch.object(generate.tempfile, "gettempdir", return_value=d):
            with self.assertRaisesRegex(ValueError, "temporary directory"):
                generate.run({"out": str(Path(d) / "arbitrary.webm")})

    def test_job_file_and_output_must_be_generated_uuid_paths(self):
        with tempfile.TemporaryDirectory() as d, patch.object(generate.tempfile, "gettempdir", return_value=d):
            with self.assertRaisesRegex(ValueError, "job file"):
                generate.read_job(str(Path(d) / "arbitrary.json"))
            job_path = Path(d) / ("a" * 32 + ".json")
            job_path.write_text(json.dumps({"out": str(Path(d).parent / "outside.webm")}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "output path"):
                generate.read_job(str(job_path))

    def test_valid_generated_job_paths_are_accepted(self):
        with tempfile.TemporaryDirectory() as d, patch.object(generate.tempfile, "gettempdir", return_value=d):
            job_path = Path(d) / ("a" * 32 + ".json")
            job = {"prompt": "x", "out": str(Path(d) / ("a" * 32 + ".webm"))}
            job_path.write_text(json.dumps(job), encoding="utf-8")
            self.assertEqual(generate.read_job(str(job_path)), job)

    def test_valid_generated_job_paths_accept_a_temp_directory_alias(self):
        with tempfile.TemporaryDirectory() as d:
            temp = Path(d)
            alias = temp.parent / f"{temp.name}-alias"
            try:
                alias.symlink_to(temp, target_is_directory=True)
            except OSError:
                self.skipTest("this account cannot create symlinks")
            try:
                with patch.object(generate.tempfile, "gettempdir", return_value=d):
                    job_path = alias / ("a" * 32 + ".json")
                    job = {"prompt": "x", "out": str(alias / ("a" * 32 + ".webm"))}
                    job_path.write_text(json.dumps(job), encoding="utf-8")
                    self.assertEqual(generate.read_job(str(job_path)), job)
            finally:
                alias.unlink(missing_ok=True)


class PictureTests(unittest.TestCase):
    """init_image: a start picture sends the job to the picture-to-video model."""

    def test_a_720x480_png_is_taken_into_the_job_and_none_means_text_to_video(self):
        job, why = server.check({"prompt": "x", "init_image": b64(png())})
        self.assertEqual((why, job["image"]), ("", b64(png())))
        self.assertNotIn("image", server.check({"prompt": "x"})[0])
        self.assertNotIn("image", server.check({"prompt": "x", "init_image": None})[0])

    def test_everything_else_is_refused_with_a_reason(self):
        jpg_like = b"\xff\xd8\xff\xe0" + b"\0" * 40
        for image, word in ((b64(png(360, 240)), "720x480"), (b64(jpg_like), "png"), (b64(png())[:-3] + "!!!", "base64"),
                            (b64(png()[:20]), "png"), (b64(b"\0" * (server.MAX_IMAGE + 1)), "at most"), (5, "base64 png"), ("", "png")):
            with self.subTest(image=str(image)[:20]):
                job, why = server.check({"prompt": "x", "init_image": image})
                self.assertIsNone(job)
                self.assertIn(word, why)

    def test_a_png_is_checked_by_its_header_not_by_its_size_alone(self):
        wrong_magic = b64(b"\x89PNX\r\n\x1a\n" + png()[8:])
        wrong_chunk = b64(png()[:12] + b"IDAT" + png()[16:])
        for image in (wrong_magic, wrong_chunk):
            self.assertIn("png", server.check({"prompt": "x", "init_image": image})[1])

    def test_the_picture_reaches_generate_py_in_the_job_file(self):
        fake = FakeGenerate()
        with tempfile.TemporaryDirectory() as d, patch.object(server.tempfile, "gettempdir", return_value=d), patch.object(server, "JOBS", {}), \
                patch.object(server, "JOB_FILES", {}), patch.object(server, "PROCS", {}), patch.object(server.subprocess, "Popen", fake):
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)  # test server binds loopback only; DevSkim: ignore DS162092
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            for body, status in (({"prompt": "x", "init_image": b64(png())}, 202), ({"prompt": "x", "init_image": b64(png(8, 8))}, 400)):
                c = HTTPConnection("127.0.0.1", httpd.server_port, timeout=10)  # test client connects to loopback only; DevSkim: ignore DS162092
                c.request("POST", "/sdcpp/v1/vid_gen", json.dumps(body), {"Content-Type": "application/json"})
                r = c.getresponse()
                self.assertEqual(r.status, status, r.read())
                if status == 202:
                    for _ in range(100):
                        if fake.job:
                            break
                        time.sleep(0.05)
                    time.sleep(0.2)  # let the job end before the temp folder goes
        self.assertEqual(fake.job["image"], b64(png()))

    def test_check_image_has_nothing_to_say_about_a_good_picture(self):
        self.assertEqual(server.check_image(b64(png())), "")

    def test_a_picture_of_8_mb_is_taken_and_a_byte_more_is_not(self):
        limit, head = 8 * 1024 * 1024, png()[:24]  # only the header is read: the rest can be anything
        self.assertEqual(server.check_image(b64(head + b"\0" * (limit - len(head)))), "")
        for extra in (1, 3, 10_000):
            with self.subTest(extra=extra):
                self.assertIn("at most 8 MB", server.check_image(b64(head + b"\0" * (limit - len(head) + extra))))

    def test_a_text_too_long_to_be_an_8_mb_picture_is_refused_for_its_size(self):
        self.assertIn("at most 8 MB", server.check_image("!" * (3 * 8 * 1024 * 1024)))  # not decoded, so not \"not valid base64\"

    def test_the_picture_must_be_exactly_720_wide_and_480_high(self):
        for width, height in ((721, 480), (720, 481), (480, 720)):
            with self.subTest(size=(width, height)):
                why = server.check_image(b64(png(width, height)))
                self.assertIn("720x480", why)
                self.assertIn(f"({width}x{height} was sent)", why)

    def test_a_header_that_stops_short_is_refused_as_not_a_png(self):
        self.assertIn("png", server.check_image(b64(png()[:23])))

    def test_characters_outside_base64_are_refused_even_where_they_could_be_dropped(self):
        text = b64(png())
        self.assertIn("base64", server.check_image(text[:100] + "!!!!" + text[100:]))


class GenerateTests(unittest.TestCase):
    """generate.py without torch, diffusers or Pillow: which model a job uses and what it is given."""

    def run_job(self, job, have=("CogVideoX-2b", "CogVideoX-5b-I2V")):
        calls = {}
        with tempfile.TemporaryDirectory() as d:
            models = Path(d) / "models"
            for name in have:
                (models / name).mkdir(parents=True)
                (models / name / "model_index.json").write_text("{}", encoding="utf-8")
            out = Path(d) / ("a" * 32 + ".webm")
            fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
            with patch.object(generate.tempfile, "gettempdir", return_value=d), patch.dict(sys.modules, {"torch": fake_torch, "PIL": FAKE_PIL}), \
                    patch.object(generate, "MODEL", models / "CogVideoX-2b"), patch.object(generate, "I2V_MODEL", models / "CogVideoX-5b-I2V"), \
                    patch.object(generate, "embed", lambda *a: calls.__setitem__("embed", a) or ("pos", "neg")), \
                    patch.object(generate, "render", lambda *a: calls.__setitem__("render", a) or "frames"), \
                    patch.object(generate, "write_webm", lambda frames, path: calls.__setitem__("write", (frames, path))):
                generate.run({"prompt": "waves", "steps": 3, "seed": 1, "out": str(out)} | job, device="cpu")
        return calls

    def test_no_picture_is_text_to_video(self):
        calls = self.run_job({})
        self.assertEqual(calls["embed"], ("waves", "", False))
        self.assertIsNone(calls["render"][-1])

    def test_a_picture_is_picture_to_video_and_the_model_gets_it_as_rgb(self):
        calls = self.run_job({"image": b64(png())})
        self.assertEqual(calls["embed"], ("waves", "", True))
        image = calls["render"][-1]
        self.assertEqual((image.size, image.mode), ((720, 480), "RGB"))

    def test_a_missing_model_folder_says_what_to_download(self):
        with self.assertRaisesRegex(FileNotFoundError, "CogVideoX-5b-I2V is not downloaded"):
            self.run_job({"image": b64(png())}, have=("CogVideoX-2b",))
        with self.assertRaisesRegex(FileNotFoundError, "CogVideoX-2b is not downloaded"):
            self.run_job({}, have=("CogVideoX-5b-I2V",))

    def test_a_bad_picture_fails_before_any_model_is_loaded(self):
        for image in (b64(png(8, 8)), b64(b"not a png"), "%%%"):
            with self.subTest(image=image[:12]), self.assertRaises(ValueError):
                self.run_job({"image": image})

    def test_each_model_has_its_own_pipeline_and_dtype(self):
        fake_torch = types.SimpleNamespace(float16="f16", bfloat16="bf16")
        fake_diffusers = types.SimpleNamespace(CogVideoXPipeline="T2V", CogVideoXImageToVideoPipeline="I2V")
        with patch.dict(sys.modules, {"torch": fake_torch, "diffusers": fake_diffusers}):
            self.assertEqual(generate.pipeline(False), ("T2V", generate.MODEL, "f16"))
            self.assertEqual(generate.pipeline(True), ("I2V", generate.I2V_MODEL, "bf16"))


class ApiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        for p in (patch.object(server.tempfile, "gettempdir", return_value=tmp.name), patch.object(server, "JOBS", {}), patch.object(server, "JOB_FILES", {}), patch.object(server, "PROCS", {})):
            p.start()
            self.addCleanup(p.stop)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)  # test server binds loopback only; DevSkim: ignore DS162092
        self.port = self.httpd.server_port
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def request(self, method, path, body=None):
        c = HTTPConnection("127.0.0.1", self.port, timeout=10)  # test client connects to loopback only; DevSkim: ignore DS162092
        data = body if isinstance(body, bytes) else json.dumps(body) if body is not None else None  # bytes go out as they are
        c.request(method, path, data, {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.getheader("Content-Type"), r.read()

    def make_video(self, prompt="a quiet forest"):
        """POST a job and wait until it is no longer running. Returns (job id, job status JSON)."""
        status, _, data = self.request("POST", "/sdcpp/v1/vid_gen", {"prompt": prompt})
        self.assertEqual(status, 202, data)
        jid = json.loads(data)["id"]
        for _ in range(100):
            job = json.loads(self.request("GET", f"/sdcpp/v1/jobs/{jid}")[2])
            if job["status"] != "running":
                return jid, job
            time.sleep(0.05)
        raise AssertionError("the job did not finish")

    def test_finished_video_is_downloaded_from_result_url(self):
        with patch.object(server.subprocess, "Popen", FakeGenerate()):
            jid, job = self.make_video("hello")
        self.assertEqual(job["status"], "completed")
        self.assertNotIn("b64_json", job["result"])
        status, ctype, data = self.request("GET", job["result"]["result_url"])
        self.assertEqual((status, ctype, data), (200, "video/webm", b"webm:hello"))

    def test_a_running_job_shows_its_progress_and_leaves_no_file_after(self):
        gate = threading.Event()
        fake = FakeGenerate(gate=gate, progress={"phase": "sampling", "step": 7, "steps": 50})
        with patch.object(server.subprocess, "Popen", fake):
            status, _, data = self.request("POST", "/sdcpp/v1/vid_gen", {"prompt": "x"})
            jid = json.loads(data)["id"]
            for _ in range(100):  # the fake writes the file as soon as its thread runs
                job = json.loads(self.request("GET", f"/sdcpp/v1/jobs/{jid}")[2])
                if "progress" in job:
                    break
                time.sleep(0.05)
            self.assertEqual(job, {"status": "running", "progress": {"phase": "sampling", "step": 7, "steps": 50}})
            gate.set()
            for _ in range(100):
                job = json.loads(self.request("GET", f"/sdcpp/v1/jobs/{jid}")[2])
                if job["status"] != "running":
                    break
                time.sleep(0.05)
        self.assertEqual(job["status"], "completed")
        self.assertNotIn("progress", job)
        self.assertEqual(sorted(f.name for f in self.tmp.iterdir()), [f"{jid}.webm"])  # the video only: progress files are cleaned up

    def test_garbled_progress_file_is_ignored(self):
        gate = threading.Event()
        with patch.object(server.subprocess, "Popen", FakeGenerate(gate=gate)):
            _, _, data = self.request("POST", "/sdcpp/v1/vid_gen", {"prompt": "x"})
            jid = json.loads(data)["id"]
            for text in ("{not json", "[1, 2]"):
                (self.tmp / f"{jid}.webm.progress").write_text(text, encoding="utf-8")
                self.assertEqual(json.loads(self.request("GET", f"/sdcpp/v1/jobs/{jid}")[2]), {"status": "running"})
            gate.set()
            self.wait_for(jid, "completed")

    def test_the_job_gets_the_negative_prompt_and_guidance(self):
        fake = FakeGenerate()
        with patch.object(server.subprocess, "Popen", fake):
            status, _, data = self.request("POST", "/sdcpp/v1/vid_gen", {"prompt": "x", "negative_prompt": "blurry", "seed": 5,
                                                                        "sample_params": {"sample_steps": 12, "guidance": {"txt_cfg": 3.5}}})
            self.assertEqual(status, 202, data)
            for _ in range(100):
                if fake.job:
                    break
                time.sleep(0.05)
        self.assertEqual({k: fake.job[k] for k in ("prompt", "negative", "guidance", "steps", "seed")},
                         {"prompt": "x", "negative": "blurry", "guidance": 3.5, "steps": 12, "seed": 5})

    def test_no_result_for_unknown_or_running_jobs(self):
        gate = threading.Event()
        with patch.object(server.subprocess, "Popen", FakeGenerate(gate=gate)):
            status, _, data = self.request("POST", "/sdcpp/v1/vid_gen", {"prompt": "x"})
            jid = json.loads(data)["id"]
            self.assertEqual(self.request("GET", f"/sdcpp/v1/jobs/{jid}/result")[0], 404)  # still running
            self.assertEqual(self.request("POST", "/sdcpp/v1/vid_gen", {"prompt": "y"})[0], 409)
            gate.set()
            self.wait_for(jid, "completed")
        self.assertEqual(self.request("GET", "/sdcpp/v1/jobs/nope/result")[0], 404)
        self.assertEqual(self.request("GET", f"/sdcpp/v1/jobs/{jid}/other")[0], 404)

    def test_failed_job_reports_the_error_and_leaves_no_file(self):
        with patch.object(server.subprocess, "Popen", FakeGenerate(rc=1, error="RuntimeError: boom")):
            jid, job = self.make_video()
        self.assertEqual(job, {"status": "failed", "error": "RuntimeError: boom"})
        self.assertEqual(self.request("GET", f"/sdcpp/v1/jobs/{jid}/result")[0], 404)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_dropping_a_job_deletes_its_video(self):
        with patch.object(server.subprocess, "Popen", FakeGenerate()):
            ids = [self.make_video(f"v{i}")[0] for i in range(5)]
        # posting the 5th job dropped the 1st: the newest few stay
        self.assertEqual(self.request("GET", f"/sdcpp/v1/jobs/{ids[0]}/result")[0], 404)
        self.assertFalse((self.tmp / f"{ids[0]}.webm").exists())
        for jid in ids[1:]:
            self.assertEqual(self.request("GET", f"/sdcpp/v1/jobs/{jid}/result")[0], 200)
            self.assertTrue((self.tmp / f"{jid}.webm").exists())

    def post_video(self):
        status, _, data = self.request("POST", "/sdcpp/v1/vid_gen", {"prompt": "x"})
        self.assertEqual(status, 202, data)
        return json.loads(data)["id"]

    def wait_for(self, jid, status):
        for _ in range(200):
            job = json.loads(self.request("GET", f"/sdcpp/v1/jobs/{jid}")[2])
            if job["status"] == status:
                return job
            time.sleep(0.02)
        raise AssertionError(f"the job never became {status}")

    def test_cancel_stops_a_running_job_and_frees_the_server(self):
        fake = FakeGenerate(gate=threading.Event())  # never opened: only terminate() ends it
        with patch.object(server.subprocess, "Popen", fake):
            jid = self.post_video()
            for _ in range(200):  # the process is running
                if jid in server.PROCS:
                    break
                time.sleep(0.02)
            status, _, data = self.request("POST", f"/sdcpp/v1/jobs/{jid}/cancel")
            self.assertEqual(status, 200)
            job = self.wait_for(jid, "cancelled")
            self.assertTrue(fake.terminated.is_set())
            self.assertIn("cancelled", job["error"])
            self.assertEqual(self.request("GET", f"/sdcpp/v1/jobs/{jid}/result")[0], 404)
            self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), [])  # no job file, no half video
            self.assertEqual(server.PROCS, {})
            self.post_video()  # the server took the next job: no 409

    def test_a_cancel_that_comes_before_the_process_exists_still_stops_it(self):
        fake = FakeGenerate(gate=threading.Event())
        started, release = threading.Event(), threading.Event()

        def slow_popen(cmd, *args, **kwargs):
            proc = fake(cmd)
            started.set()
            release.wait(5)
            return proc
        with patch.object(server.subprocess, "Popen", slow_popen):
            jid = self.post_video()
            self.assertTrue(started.wait(5))
            self.assertEqual(self.request("POST", f"/sdcpp/v1/jobs/{jid}/cancel")[0], 200)  # PROCS has nothing to terminate yet
            release.set()
            self.wait_for(jid, "cancelled")
            self.assertTrue(fake.terminated.is_set())

    def test_worker_stops_cleanly_if_its_job_record_is_removed_before_process_start(self):
        fake = FakeGenerate(gate=threading.Event())
        entered, release = threading.Event(), threading.Event()

        def delayed_popen(cmd, *args, **kwargs):
            proc = fake(cmd)
            entered.set()
            release.wait(5)
            return proc

        with patch.object(server.subprocess, "Popen", delayed_popen):
            jid = self.post_video()
            self.assertTrue(entered.wait(5))
            with server.LOCK:
                server.JOBS.pop(jid)
            release.set()
            self.assertTrue(fake.terminated.wait(5))
            for _ in range(100):
                if not server.PROCS and not list(self.tmp.iterdir()):
                    break
                time.sleep(0.02)
        self.assertEqual(server.PROCS, {})
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_a_process_that_cannot_start_ends_the_job_and_frees_the_server(self):
        with patch.object(server.subprocess, "Popen", side_effect=OSError("no python here")):
            jid = self.post_video()
            job = self.wait_for(jid, "failed")
            self.assertIn("no python here", job["error"])
            self.assertEqual(self.request("GET", f"/sdcpp/v1/jobs/{jid}/result")[0], 404)
            self.assertEqual(server.PROCS, {})
            self.assertEqual(list(self.tmp.iterdir()), [])
            again = self.post_video()  # not a 409: nothing is running any more
            self.wait_for(again, "failed")

    def test_a_job_file_that_cannot_be_written_ends_the_job_and_frees_the_server(self):
        started = []
        with patch.object(server.Path, "write_text", side_effect=OSError("disk full")), \
                patch.object(server.subprocess, "Popen", lambda *a, **k: started.append(a)):
            jid = self.post_video()
            job = self.wait_for(jid, "failed")
            self.assertIn("disk full", job["error"])
            self.assertEqual(started, [])  # no process without its job file
            again = self.post_video()
            self.wait_for(again, "failed")

    def test_a_job_that_ends_with_an_error_fails_even_if_a_video_was_left_behind(self):
        with patch.object(server.subprocess, "Popen", FakeGenerate(rc=1, video=True)):
            jid, job = self.make_video()
        self.assertEqual(job, {"status": "failed", "error": "the generation process ended with code 1"})
        self.assertEqual(self.request("GET", f"/sdcpp/v1/jobs/{jid}/result")[0], 404)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_a_job_that_ends_cleanly_without_a_video_fails(self):
        with patch.object(server.subprocess, "Popen", FakeGenerate(rc=0, video=False)):
            jid, job = self.make_video()
        self.assertEqual(job, {"status": "failed", "error": "the generation process ended with code 0"})
        self.assertEqual(self.request("GET", f"/sdcpp/v1/jobs/{jid}/result")[0], 404)

    def test_a_process_that_was_killed_is_reported_as_probably_out_of_memory(self):
        for rc in (-9, 137):
            with self.subTest(rc=rc), patch.object(server.subprocess, "Popen", FakeGenerate(rc=rc)):
                _, job = self.make_video()
                self.assertEqual(job["status"], "failed")
                self.assertIn(f"ended with code {rc}", job["error"])
                self.assertIn("out of memory", job["error"])

    def test_other_exit_codes_do_not_blame_the_memory(self):
        for rc in (1, 2, -11, 139):
            with self.subTest(rc=rc), patch.object(server.subprocess, "Popen", FakeGenerate(rc=rc)):
                _, job = self.make_video()
                self.assertEqual(job, {"status": "failed", "error": f"the generation process ended with code {rc}"})

    def test_the_error_generate_py_wrote_wins_over_the_memory_guess(self):
        with patch.object(server.subprocess, "Popen", FakeGenerate(rc=-9, error="torch.OutOfMemoryError: CUDA out of memory")):
            _, job = self.make_video()
        self.assertEqual(job, {"status": "failed", "error": "torch.OutOfMemoryError: CUDA out of memory"})

    def test_a_finished_job_tells_the_agent_what_it_got(self):
        with patch.object(server.subprocess, "Popen", FakeGenerate()):
            status, _, data = self.request("POST", "/sdcpp/v1/vid_gen", {"prompt": "x"})
            self.assertEqual(status, 202)
            jid = json.loads(data)["id"]
            self.assertEqual(json.loads(data), {"id": jid, "poll_url": f"/sdcpp/v1/jobs/{jid}"})
            self.wait_for(jid, "completed")
        status, _, data = self.request("GET", f"/sdcpp/v1/jobs/{jid}")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data), {"status": "completed", "result": {"output_format": "webm", "frame_count": 49, "fps": 8,
                                                                               "result_url": f"/sdcpp/v1/jobs/{jid}/result"}})

    def test_the_service_says_what_it_can_make_and_does_not_know_other_jobs(self):
        status, _, data = self.request("GET", "/sdcpp/v1/capabilities")
        self.assertEqual((status, json.loads(data)), (200, {"supported_modes": ["vid_gen"], "model": {"stem": "CogVideoX-2b"}}))
        self.assertEqual(self.request("GET", "/sdcpp/v1/jobs/" + "a" * 32)[0], 404)
        self.assertEqual(self.request("GET", "/sdcpp/v1/elsewhere")[0], 404)

    def test_a_body_that_is_not_a_json_object_gets_a_400_and_starts_nothing(self):
        for body, why in ((b"{not json", "body is not JSON"), (b"\x80\x81\x82", "body is not JSON"),
                          (b"[1, 2]", "body must be a JSON object"), (b'"a quiet forest"', "body must be a JSON object"),
                          (b"", "empty prompt"), (b"{}", "empty prompt"), (b'{"prompt": 5}', "empty prompt")):
            with self.subTest(body=body):
                status, ctype, data = self.request("POST", "/sdcpp/v1/vid_gen", body)
                self.assertEqual((status, ctype, json.loads(data)), (400, "application/json", {"error": why}))
        self.assertEqual((server.JOBS, server.PROCS), ({}, {}))

    def test_a_post_without_a_content_length_is_an_empty_request_and_does_not_hang(self):
        s = socket.socket()
        s.settimeout(3)
        s.connect(("127.0.0.1", self.port))  # test uses a loopback socket; DevSkim: ignore DS162092
        self.addCleanup(s.close)
        s.sendall(b"POST /sdcpp/v1/vid_gen HTTP/1.0\r\nHost: x\r\n\r\n")
        reply = s.makefile("rb").read()  # the server closes the connection after its answer
        self.assertTrue(reply.startswith(b"HTTP/1.0 400 "), reply)
        self.assertIn(b"empty prompt", reply)

    def test_only_the_cancel_route_cancels_a_job(self):
        gate = threading.Event()
        with patch.object(server.subprocess, "Popen", FakeGenerate(gate=gate)):
            jid = self.post_video()
            for path in (f"/sdcpp/v1/jobs/{jid}", f"/sdcpp/v1/jobs/{jid}/status", f"/sdcpp/v1/jobs/{jid}/cancelled",
                         f"/sdcpp/v2/jobs/{jid}/cancel", f"/other/{jid}/cancel", "/sdcpp/v1/jobs/cancel", "/sdcpp/v1/jobs//cancel"):
                with self.subTest(path=path):
                    self.assertEqual(self.request("POST", path)[0], 404)
                    self.assertEqual(json.loads(self.request("GET", f"/sdcpp/v1/jobs/{jid}")[2]), {"status": "running"})  # not asked to stop
            self.assertEqual(self.request("POST", f"/sdcpp/v1/jobs/{jid}/cancel")[0], 200)
            self.wait_for(jid, "cancelled")

    def test_a_video_that_vanished_from_the_temp_folder_does_not_stop_the_next_job(self):
        with patch.object(server.subprocess, "Popen", FakeGenerate()):
            ids = [self.make_video(f"v{i}")[0] for i in range(4)]
            (self.tmp / f"{ids[0]}.webm").unlink()  # a temp-folder cleaner took it
            self.wait_for(self.post_video(), "completed")  # this one drops the first job, whose file is already gone
        self.assertEqual(self.request("GET", f"/sdcpp/v1/jobs/{ids[0]}")[0], 404)

    def test_cancel_of_an_unknown_job_is_a_404(self):
        self.assertEqual(self.request("POST", "/sdcpp/v1/jobs/nope/cancel")[0], 404)
        self.assertEqual(self.request("POST", "/sdcpp/v1/jobs//cancel")[0], 404)

    def test_cancel_of_a_finished_job_changes_nothing(self):
        with patch.object(server.subprocess, "Popen", FakeGenerate()):
            jid, job = self.make_video("hello")
        self.assertEqual(self.request("POST", f"/sdcpp/v1/jobs/{jid}/cancel")[0], 200)
        self.assertEqual(json.loads(self.request("GET", f"/sdcpp/v1/jobs/{jid}")[2])["status"], "completed")
        self.assertEqual(self.request("GET", f"/sdcpp/v1/jobs/{jid}/result")[0], 200)

    def test_a_client_that_stops_reading_does_not_block_the_next_job(self):
        with patch.object(server.subprocess, "Popen", FakeGenerate(size=64 * 1024 * 1024)):
            jid, _ = self.make_video()
            s = socket.socket()
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            s.connect(("127.0.0.1", self.port))  # test uses a loopback socket; DevSkim: ignore DS162092
            self.addCleanup(s.close)
            s.sendall(f"GET /sdcpp/v1/jobs/{jid}/result HTTP/1.1\r\nHost: x\r\n\r\n".encode())
            time.sleep(0.5)  # the server is now stuck writing to this client
            started = time.time()
            status, _, data = self.request("POST", "/sdcpp/v1/vid_gen", {"prompt": "next"})
            self.assertEqual(status, 202, data)
            self.assertLess(time.time() - started, 3)


if __name__ == "__main__":
    unittest.main()
