"""Names that reach the disk stay inside their folder: chat ids, media names, model paths, cogvideo job files, and the login lockout.

Like the other agent tests this needs fastapi and httpx (skipped without them). From core:  python -m unittest discover -s tests
"""
import importlib.util
import os
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

if not all(importlib.util.find_spec(m) for m in ("fastapi", "httpx")):
    raise unittest.SkipTest("fastapi and httpx are not installed here; run these tests in the agent container")

TEST_VALUE = "test"
os.environ["BUIA_PASSWORD"] = TEST_VALUE
CORE = Path(__file__).resolve().parents[1]
for sub in ("agent", "cogvideo"):
    sys.path.insert(0, str(CORE / sub))
_memory_files = os.environ.pop("MEMORY_FILES", None)
try:
    import agent  # noqa: E402
finally:
    if _memory_files is not None:
        os.environ["MEMORY_FILES"] = _memory_files
import auth  # noqa: E402
import generate  # noqa: E402
import sdmodels  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from buia_test_support import configure_agent_data  # noqa: E402

configure_agent_data(agent)


class UnderTests(unittest.TestCase):
    def test_a_plain_name_stays_in_the_folder(self):
        self.assertEqual(agent.under(agent.CHATS, "20260101-000000-abcd.json", "x"), agent.CHATS / "20260101-000000-abcd.json")

    def test_names_that_leave_the_folder_are_refused(self):
        for name in ("../x.json", "a/../../x.json", "/etc/passwd", "..", ""):
            with self.subTest(name=name), self.assertRaises(HTTPException) as caught:
                agent.under(agent.CHATS, name, "no such chat")
            self.assertEqual(caught.exception.status_code, 404)

    def test_the_media_routes_refuse_names_that_are_not_made_by_the_agent(self):
        with TestClient(agent.app, base_url="http://localhost") as client:  # test host is loopback; DevSkim: ignore DS162092
            self.assertEqual(client.post("/api/login", json={"password": TEST_VALUE}).status_code, 200)
            for name in ("..%2Fsecret.png", "x%2F..%2F..%2Fsecret.png", "not-made-here.png"):
                with self.subTest(name=name):
                    self.assertEqual(client.get(f"/api/media/{name}").status_code, 404)
                    self.assertIn(client.delete(f"/api/media/{name}").status_code, (404, 405))  # 405: the static mount answers an encoded slash
            for cid in ("..%2F..%2Fsecret", "20260101-000000-zzzz"):
                with self.subTest(cid=cid):
                    self.assertEqual(client.get(f"/api/chats/{cid}").status_code, 404)


class ModelPathTests(unittest.TestCase):
    def test_model_file_names_are_relative_preset_paths(self):
        self.assertEqual(sdmodels.file_name(("o/r", "models/model.gguf")), "model.gguf")
        self.assertEqual(sdmodels.file_name(("o/r", "remote/model.gguf", "custom/sub/model.gguf")), "custom/sub/model.gguf")

    def test_model_paths_must_stay_inside_the_models_folder(self):
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(sdmodels, "SD_DIR", Path(d)):
            root = Path(d).resolve()
            self.assertEqual(sdmodels.dest(("o/r", "dir/model.gguf")), root / "model.gguf")
            self.assertEqual(sdmodels.dest(("o/r", "x", "dir/sub/model.gguf")), root / "dir" / "sub" / "model.gguf")
            for bad in ("../model.gguf", "dir/../../model.gguf", "/etc/passwd", "a\\b", "c:/x", "dir//x", ""):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    sdmodels.dest(("o/r", "x", bad))

    def test_a_symlink_that_points_out_of_the_models_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as outside:
            link = Path(d) / "link"
            try:
                link.symlink_to(outside, target_is_directory=True)
            except OSError:
                self.skipTest("this account cannot create symlinks")
            with unittest.mock.patch.object(sdmodels, "SD_DIR", Path(d)), self.assertRaises(ValueError):
                sdmodels.dest(("o/r", "x", "link/model.gguf"))


class CogVideoNameTests(unittest.TestCase):
    def test_only_generated_file_names_of_the_temp_folder_are_accepted(self):
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(generate.tempfile, "gettempdir", return_value=d):
            good = "a" * 32
            self.assertEqual(generate.generated(good + ".webm"), os.path.join(os.path.realpath(d), good + ".webm"))
            for bad in (good + ".txt", good.upper() + ".webm", "a" * 31 + ".webm", "../" + good + ".webm", "sub/" + good + ".json", good):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    generate.generated(bad)

    def test_webm_writer_accepts_only_generated_outputs_in_the_temp_folder(self):
        frames = unittest.mock.Mock()
        frames.shape = (1, 2, 3, 3)
        frames.tobytes.return_value = b"frames"
        imageio_ffmpeg = unittest.mock.Mock()
        imageio_ffmpeg.get_ffmpeg_exe.return_value = "ffmpeg"
        name = "a" * 32 + ".webm"
        with tempfile.TemporaryDirectory() as d, \
                unittest.mock.patch.object(generate.tempfile, "gettempdir", return_value=d), \
                unittest.mock.patch.dict(sys.modules, {"imageio_ffmpeg": imageio_ffmpeg}):
            output = Path(d) / name
            with unittest.mock.patch.object(generate.subprocess, "run") as run:
                generate.write_webm(frames, output)
            self.assertEqual(run.call_args.args[0][-1], str(output))

            for bad in (Path(d) / "not-generated.webm", Path(d).parent / name):
                with self.subTest(path=bad), unittest.mock.patch.object(generate.subprocess, "run") as run:
                    with self.assertRaises(ValueError):
                        generate.write_webm(None, bad)
                    run.assert_not_called()


class LockoutTests(unittest.TestCase):
    def setUp(self):
        auth.lockout.update(fails=0, until=0.0)
        self.addCleanup(auth.lockout.update, fails=0, until=0.0)

    def test_five_wrong_passwords_lock_logins_out_and_a_right_one_resets_the_count(self):
        async def no_wait(_seconds):
            return None

        with unittest.mock.patch.object(auth.asyncio, "sleep", no_wait), \
                TestClient(agent.app, base_url="http://localhost") as client:  # test host is loopback; DevSkim: ignore DS162092
            for _ in range(auth.MAX_FAILS - 1):
                self.assertEqual(client.post("/api/login", json={"password": "wrong"}).status_code, 401)
            self.assertEqual(client.post("/api/login", json={"password": TEST_VALUE}).status_code, 200)  # resets the count
            for _ in range(auth.MAX_FAILS):
                self.assertEqual(client.post("/api/login", json={"password": "wrong"}).status_code, 401)
            self.assertEqual(client.post("/api/login", json={"password": TEST_VALUE}).status_code, 429)  # locked, even for the right one


if __name__ == "__main__":
    unittest.main()
