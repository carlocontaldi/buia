"""Tests for the Image panel's routes in agent/agent.py (/api/image/*): the form of a model, starting a job, the progress it reports from the
image server's log, cancelling, and sharing the one GPU with the Video panel and the chat. They reuse the fake sd-server of test_video_api.py.

Like test_sd_job.py they need fastapi and httpx (skipped without them). From core:  python -m unittest discover -s tests
"""
import base64
import importlib.util
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

if not all(importlib.util.find_spec(m) for m in ("fastapi", "httpx")):
    raise unittest.SkipTest("fastapi and httpx are not installed here; run these tests in the agent container")
from http.server import ThreadingHTTPServer  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402
from test_video_api import TEST_VALUE, Fake, agent, bar  # noqa: E402

IMAGE = b"fake-png-bytes"
DONE = {"status": "completed", "result": {"output_format": "png", "images": [{"index": 0, "b64_json": base64.b64encode(IMAGE).decode()}]}}
GENERATING = {"status": "running"}


class ImageApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Fake)  # fake backend binds loopback only; DevSkim: ignore DS162092
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.httpd.server_port}"  # fake backend is loopback only; DevSkim: ignore DS162092
        cls.client = TestClient(agent.app, base_url="http://localhost")  # test host is loopback; DevSkim: ignore DS162092
        if cls.client.post("/api/login", json={"password": TEST_VALUE}).status_code != 200:
            raise RuntimeError("test login failed")

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.client.close()

    def setUp(self):
        async def no_unload():
            return []
        self.logdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.logdir, ignore_errors=True)
        self.seen = []
        self.saved = (agent.SD_URL, agent.models.unload_all, agent.SD_LOG_DIR)
        agent.SD_URL, agent.models.unload_all, agent.SD_LOG_DIR = self.url, no_unload, self.logdir
        Fake.script, Fake.logs, Fake.log_path, Fake.polls, Fake.posted, Fake.fail_polls = [DONE], [], self.logdir / "active-image.log", 0, [], 0
        Fake.cancels, Fake.cancel_code, Fake.dropped, Fake.dropped_polls = [], 200, False, 0
        for jobs in (agent.VIDEO_JOBS, agent.IMAGE_JOBS):
            jobs.clear()
        agent.ACTIVE_CHATS.clear()
        with agent.GPU_LOCK:
            agent.GPU_OWNER = None
        shutil.rmtree(agent.GENERATED, ignore_errors=True)
        sleeps = patch.object(agent.time, "sleep", self.record)
        sleeps.start()
        self.addCleanup(sleeps.stop)

    def tearDown(self):
        agent.SD_URL, agent.models.unload_all, agent.SD_LOG_DIR = self.saved
        for jobs in (agent.VIDEO_JOBS, agent.IMAGE_JOBS):
            jobs.clear()
        agent.ACTIVE_CHATS.clear()
        with agent.GPU_LOCK:
            agent.GPU_OWNER = None

    def record(self, seconds):  # the sleep between two polls is where the job is recorded, so the test never waits
        with agent.VIDEO_LOCK:
            for job in agent.IMAGE_JOBS.values():
                self.seen.append((job["phase"], job["step"], job["steps"], job["percent"], job["queue"]))

    def start(self, model="", **values):
        return self.client.post("/api/image/jobs", json={"model": model, "values": {"prompt": "a red fox"} | values})

    def finish(self, jid):
        for _ in range(400):
            j = self.client.get(f"/api/image/jobs/{jid}").json()
            if j["state"] != "running":
                return j
            threading.Event().wait(0.02)
        raise AssertionError("the job did not finish")

    def wait_polled(self):
        for _ in range(400):
            if Fake.polls:
                return
            threading.Event().wait(0.02)
        raise AssertionError("the job was never polled")

    # ---- the form of a model
    def test_params_carry_what_the_models_flags_set(self):
        r = self.client.get("/api/image/params", params={"model": "z-image-turbo"}).json()
        f = {x["key"]: x for x in r["fields"]}
        self.assertEqual((r["engine"], f["steps"]["placeholder"], f["cfg_scale"]["placeholder"]), ("sd", "8", "1.0"))
        self.assertEqual((f["width"]["max"], f["steps"]["max"]), (agent.IMAGE_MAX_SIDE, agent.IMAGE_MAX_STEPS))
        none = {x["key"]: x for x in self.client.get("/api/image/params").json()["fields"]}  # the server as started: its flags are not known
        self.assertEqual(none["steps"]["placeholder"], "model default")

    def test_params_of_an_unknown_or_video_model_are_refused(self):
        self.assertEqual(self.client.get("/api/image/params", params={"model": "nope"}).status_code, 404)
        self.assertEqual(self.client.get("/api/image/params", params={"model": "wan21-t2v-1.3b"}).status_code, 404)

    def test_everything_needs_the_login(self):
        with TestClient(agent.app, base_url="http://localhost") as anon:  # test host is loopback; DevSkim: ignore DS162092
            for method, path in (("get", "/api/image/params"), ("get", "/api/image/jobs"), ("get", "/api/image/jobs/x"),
                                 ("post", "/api/image/jobs"), ("post", "/api/image/jobs/x/cancel")):
                self.assertEqual(getattr(anon, method)(path).status_code, 401, path)

    # ---- a job
    def test_a_job_follows_the_image_log_and_ends_with_the_picture(self):
        run = {"status": "running"}
        Fake.script = [{"status": "queued", "queue_position": 1}, run, run, run, run, DONE]
        Fake.logs = ["", "[INFO] start\n", bar(1, 3, "MB/s", "#", False), bar(1, 4) + bar(2, 4), bar(4, 4)]
        (self.logdir / "active-video.log").write_text("old " + bar(9, 10), encoding="utf-8")  # another server's log is not this job's
        r = self.start(width="320", steps="4", cfg_scale="5", sampler="euler", seed="9", negative_prompt="blurry")
        self.assertEqual(r.status_code, 200, r.text)
        j = self.finish(r.json()["id"])
        self.assertEqual(self.seen, [("queued", 0, 0, 0, 1), ("starting", 0, 0, 0, 0), ("loading", 1, 3, 13, 0), ("sampling", 2, 4, 50, 0),
                                     ("decoding", 0, 0, 80, 0)])  # no VAE tiles: after the last step the picture is being decoded
        self.assertEqual((j["state"], j["percent"], j["seed"], j["prompt"]), ("done", 100, 9, "a red fox"))
        self.assertEqual((j["result"]["kind"], j["result"]["mime"]), ("image", "image/png"))
        self.assertEqual(self.client.get(j["result"]["url"]).content, IMAGE)
        self.assertEqual(Fake.posted, [{"prompt": "a red fox", "negative_prompt": "blurry", "seed": 9, "width": 320, "height": 512, "output_format": "png",
                                        "sample_params": {"sample_steps": 4, "guidance": {"txt_cfg": 5.0}, "sample_method": "euler"}}])
        self.assertEqual(self.client.get("/api/video/jobs").json(), [])  # the Video panel does not list it
        self.assertEqual([x["id"] for x in self.client.get("/api/image/jobs").json()], [j["id"]])

    def test_defaults_leave_the_models_own_steps_alone(self):
        self.finish(self.start(seed="1").json()["id"])
        self.assertEqual(Fake.posted, [{"prompt": "a red fox", "seed": 1, "width": 512, "height": 512, "output_format": "png"}])

    def test_a_failed_job_is_an_error_with_the_servers_message(self):
        Fake.script = [{"status": "failed", "error": "out of memory"}]
        j = self.finish(self.start().json()["id"])
        self.assertEqual((j["state"], j["error"]), ("error", "image job failed: out of memory"))

    def test_server_that_is_not_running_is_an_error_not_a_hang(self):
        with patch.object(agent, "SD_URL", "http://127.0.0.1:9"):  # unreachable loopback endpoint tests error reporting; DevSkim: ignore DS162092
            j = self.finish(self.start().json()["id"])
        self.assertEqual(j["state"], "error")
        self.assertIn("docker compose --profile sd up -d", j["error"])

    # ---- the form is checked, the model must be in use
    def test_bad_values_are_a_400_and_start_nothing(self):
        r = self.start(width="100")
        self.assertEqual((r.status_code, "Width" in r.json()["detail"]), (400, True))
        self.assertEqual((self.start(prompt="  ").status_code, agent.IMAGE_JOBS, Fake.posted), (400, {}, []))

    def test_a_model_that_is_not_in_use_is_a_409(self):
        self.assertEqual(self.start(model="z-image-turbo").status_code, 409)
        self.assertEqual(self.start(model="wan21-t2v-1.3b").status_code, 409)  # a video model
        self.assertEqual(self.start(model="nope").status_code, 404)
        with patch.object(agent.sdmodels, "is_active", lambda p: True):
            self.assertEqual(self.start(model="wan21-t2v-1.3b").status_code, 409)  # even when it is the one in use: it makes videos
            r = self.start(model="z-image-turbo")
        self.assertEqual(r.status_code, 200)
        self.finish(r.json()["id"])  # a job left running would post to the next test's fake server

    # ---- cancelling
    def test_cancelling_a_queued_job_needs_no_restart(self):
        Fake.script = [{"status": "queued", "queue_position": 1}]
        jid = self.start().json()["id"]
        self.wait_polled()
        with patch.object(agent.sdmodels, "restart_server") as restart:
            self.client.post(f"/api/image/jobs/{jid}/cancel")
            j = self.finish(jid)
        self.assertEqual(j["state"], "cancelled")
        restart.assert_not_called()

    def test_cancelling_a_generating_job_restarts_the_image_server(self):
        Fake.script, Fake.cancel_code = [GENERATING], 409  # sd-server: "cannot be interrupted yet"
        restarted = []

        def restart(kind):
            Fake.dropped = True
            restarted.append(kind)
        jid = self.start().json()["id"]
        self.wait_polled()
        with patch.object(agent.sdmodels, "restart_server", restart):
            self.client.post(f"/api/image/jobs/{jid}/cancel")
            j = self.finish(jid)
        self.assertEqual((j["state"], restarted), ("cancelled", ["image"]))
        self.assertFalse(agent.video_busy())
        self.assertIsNone(agent.GPU_OWNER)

    def test_cancelling_a_finished_or_unknown_job_is_harmless(self):
        jid = self.start().json()["id"]
        self.finish(jid)
        r = self.client.post(f"/api/image/jobs/{jid}/cancel")
        self.assertEqual((r.status_code, r.json()["state"], Fake.cancels), (200, "done", []))
        self.assertEqual(self.client.post("/api/image/jobs/nope/cancel").status_code, 404)
        self.assertEqual(self.client.get("/api/image/jobs/nope").status_code, 404)

    # ---- one GPU
    def test_one_job_at_a_time_across_both_panels_and_the_chat(self):
        agent.IMAGE_JOBS["busy"] = {"id": "busy", "state": "running", "started": 0}
        self.assertEqual(self.start().status_code, 409)
        self.assertEqual(self.client.post("/api/video/jobs", json={"values": {"prompt": "a quiet forest"}}).status_code, 409)  # the Video panel waits too
        self.assertEqual(self.client.post("/api/chat", json={"message": "hello"}).status_code, 409)
        agent.IMAGE_JOBS.clear()
        agent.VIDEO_JOBS["busy"] = {"id": "busy", "state": "running", "started": 0}
        self.assertEqual(self.start().status_code, 409)  # and the Image panel waits for a video

    def test_a_job_that_is_over_does_not_block_the_next(self):
        agent.IMAGE_JOBS["old"] = {"id": "old", "state": "done", "started": 0}
        r = self.start()
        self.assertEqual(r.status_code, 200)
        self.finish(r.json()["id"])

    def test_a_worker_that_cannot_start_ends_the_job_and_frees_the_gpu(self):
        class Boom(Exception):
            pass

        with patch.object(agent.threading, "Thread") as thread:
            thread.return_value.start.side_effect = Boom("no thread")
            with self.assertRaises(Boom):
                self.start()
        self.assertEqual([(j["state"], j["error"]) for j in agent.IMAGE_JOBS.values()], [("error", "image worker could not be started")])
        self.assertIsNone(agent.GPU_OWNER)
        r = self.start()
        self.assertEqual(r.status_code, 200)
        self.finish(r.json()["id"])

    def test_only_the_newest_jobs_are_kept_and_listed_newest_first(self):
        ids = []
        for _ in range(agent.VIDEO_KEEP + 2):
            Fake.polls = 0
            ids.append(self.start().json()["id"])
            self.finish(ids[-1])
        self.assertEqual([j["id"] for j in self.client.get("/api/image/jobs").json()], ids[::-1][:agent.VIDEO_KEEP])
        self.assertEqual(self.client.get(f"/api/image/jobs/{ids[0]}").status_code, 404)


if __name__ == "__main__":
    unittest.main()
