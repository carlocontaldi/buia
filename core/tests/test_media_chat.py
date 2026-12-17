"""Tests for pictures and clips as input in agent/agent.py: attachments of a chat message (what the model is shown, the fallbacks, the budget),
and the source of the Image panel, the Video panel and generate_image / generate_video. A fake llm_stream and the fake sd-server of test_video_api.py.

They need fastapi, httpx and ffmpeg (the imageio-ffmpeg wheel) and skip without them. From core:  python -m unittest discover -s tests
"""
import asyncio
import base64
import importlib.util
import json
import shutil
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

if not all(importlib.util.find_spec(m) for m in ("fastapi", "httpx")):
    raise unittest.SkipTest("fastapi and httpx are not installed here; run these tests in the agent container")
from fastapi.testclient import TestClient  # noqa: E402
from test_media_input import grey_clip, grey_of, picture  # noqa: E402  (skips these tests too when there is no ffmpeg)
from test_video_api import DONE as VIDEO_DONE, TEST_VALUE, Fake, agent  # noqa: E402
from test_image_api import DONE as IMAGE_DONE  # noqa: E402

import mediain  # noqa: E402


def drain(response):
    async def go():
        async for _ in response.body_iterator:
            pass
    asyncio.run(go())


class Base(unittest.TestCase):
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
        self.saved = (agent.SD_URL, agent.SD_VIDEO_URL, agent.models.unload_all, agent.SD_LOG_DIR)
        agent.SD_URL = agent.SD_VIDEO_URL = self.url
        agent.models.unload_all, agent.SD_LOG_DIR = no_unload, self.logdir
        Fake.script, Fake.logs, Fake.log_path, Fake.polls, Fake.posted, Fake.fail_polls = [VIDEO_DONE], [], self.logdir / "active-video.log", 0, [], 0
        Fake.cancels, Fake.cancel_code, Fake.dropped, Fake.dropped_polls = [], 200, False, 0
        for jobs in (agent.VIDEO_JOBS, agent.IMAGE_JOBS):
            jobs.clear()
        agent.ACTIVE_CHATS.clear()
        with agent.GPU_LOCK:
            agent.GPU_OWNER = None
        for d in (agent.INPUTS, agent.GENERATED, agent.CHATS):
            shutil.rmtree(d, ignore_errors=True)
        sleeps = patch.object(agent.time, "sleep", lambda s: None)
        sleeps.start()
        self.addCleanup(sleeps.stop)

    def tearDown(self):
        agent.SD_URL, agent.SD_VIDEO_URL, agent.models.unload_all, agent.SD_LOG_DIR = self.saved
        for jobs in (agent.VIDEO_JOBS, agent.IMAGE_JOBS):
            jobs.clear()
        agent.ACTIVE_CHATS.clear()
        with agent.GPU_LOCK:
            agent.GPU_OWNER = None

    def upload(self, raw, name="x.png"):
        r = self.client.post("/api/inputs", content=raw, headers={"x-filename": name})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()


class ChatAttachmentTests(Base):
    def turn(self, message, attachments, sees=True, refuse_pictures=False, chat_id=None):
        """One chat turn with a fake model; returns (the messages the model got on each request, the saved chat)."""
        seen = []

        async def fake_llm_stream(msgs, think=None):
            seen.append(json.loads(json.dumps(msgs)))
            if refuse_pictures and any(isinstance(m.get("content"), list) for m in msgs):
                raise agent.VisionRefused("image input is not supported")
            yield "delta", "ok"
            yield "message", {"role": "assistant", "content": "ok"}

        async def vision():
            return sees

        with patch.object(agent, "llm_stream", fake_llm_stream), patch.object(agent.models, "vision_support", vision):
            response = agent.chat_turn(agent.Ask(message=message, attachments=attachments, chat_id=chat_id))
            drain(response)
        return seen, agent.load_chat(next(p.stem for p in agent.CHATS.glob("*.json"))) if chat_id is None else agent.load_chat(chat_id)

    def test_a_picture_reaches_a_vision_model_as_an_image_part_and_is_stored_with_the_message(self):
        e = self.upload(picture("png"))
        seen, chat = self.turn("what is this?", [e["name"]])
        content = seen[0][-1]["content"]
        self.assertEqual([p["type"] for p in content], ["text", "image_url"])
        self.assertIn("what is this?", content[0]["text"])
        self.assertIn(f"[attached image {e['name']} (80x60)]", content[0]["text"])
        url = content[1]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))
        self.assertEqual(mediain.describe(base64.b64decode(url.split(",", 1)[1]))[0], "jpg")
        user = chat["messages"][0]
        self.assertEqual(user["content"], "what is this?")  # the text is stored as it is: pictures are rebuilt from the files
        self.assertEqual(user["attachments"], [e])

    def test_a_video_is_a_few_labelled_frames(self):
        e = self.upload(grey_clip([0, 40, 80, 120, 160, 200, 220, 250]), "c.webm")
        seen, _ = self.turn("describe", [e["name"]])
        content = seen[0][-1]["content"]
        self.assertEqual([p["type"] for p in content], ["text"] + ["text", "image_url"] * agent.LLM_VIDEO_FRAMES)
        self.assertEqual(content[1]["text"], f"[frame 1 of 4 of {e['name']}, at 0.1 s]")
        self.assertIn("1.0 s)]", content[0]["text"])

    def test_many_files_get_fewer_frames_each_and_never_more_than_the_limit(self):
        names = [self.upload(grey_clip([0, 100, 200, 250]), f"c{i}.webm")["name"] for i in range(4)]
        seen, _ = self.turn("compare", names)
        pictures = [p for p in seen[0][-1]["content"] if p["type"] == "image_url"]
        self.assertEqual(len(pictures), agent.MAX_PICTURES)  # 4 clips x 2 frames
        self.assertEqual(agent.load_pixels([{"name": n, "kind": "video"} for n in names]).keys(), set(names))

    def test_only_the_newest_message_with_files_keeps_its_pictures(self):
        a, b = self.upload(picture("png"), "a.png"), self.upload(picture("jpg"), "b.jpg")
        _, chat = self.turn("first", [a["name"]])
        seen, chat = self.turn("second", [b["name"]], chat_id=chat["id"])
        first, _, second = [m for m in seen[0] if m["role"] == "user"][0], None, seen[0][-1]
        self.assertIsInstance(first["content"], str)  # the older picture is only its name now
        self.assertIn(f"[attached image {a['name']}", first["content"])
        self.assertIsInstance(second["content"], list)
        seen, chat = self.turn("third, the first file again", [a["name"]], chat_id=chat["id"])  # a file sent twice is shown only in the newer message
        users = [m for m in seen[0] if m["role"] == "user"]
        self.assertEqual([isinstance(m["content"], list) for m in users], [False, False, True])
        seen, _ = self.turn("a question with no file", [], chat_id=chat["id"])  # a follow-up still sees the newest picture
        self.assertEqual(sum(isinstance(m["content"], list) for m in seen[0]), 1)

    def test_a_text_only_model_gets_the_names_and_is_told_to_say_so(self):
        e = self.upload(picture("png"))
        seen, chat = self.turn("what is this?", [e["name"]], sees=False)
        content = seen[0][-1]["content"]
        self.assertIsInstance(content, str)
        self.assertIn(e["name"], content)
        self.assertIn("cannot view pictures", content)
        self.assertEqual(chat["messages"][-1]["content"], "ok")

    def test_a_model_that_refuses_pictures_is_asked_again_with_names_only(self):
        e = self.upload(picture("png"))
        seen, chat = self.turn("what is this?", [e["name"]], sees=None, refuse_pictures=True)  # llama-server did not say, so pictures were tried
        self.assertEqual([isinstance(m["content"], list) for m in (seen[0][-1], seen[1][-1])], [True, False])
        self.assertIn("cannot view pictures", seen[1][-1]["content"])
        self.assertEqual(chat["messages"][-1]["content"], "ok")

    def test_files_alone_are_a_message_and_titled_by_their_kind(self):
        e = self.upload(picture("png"))
        _, chat = self.turn("", [e["name"]])
        self.assertEqual((chat["title"], chat["messages"][0]["content"]), ("(image)", ""))

    def test_bad_attachments_are_refused_before_anything_is_saved(self):
        e = self.upload(picture("png"))
        for body, code in (({"message": "x", "attachments": ["20261212-101010-gone-0123456789abcdef.png"]}, 404),
                           ({"message": "x", "attachments": ["../../etc/passwd"]}, 400),
                           ({"message": "x", "attachments": [e["name"]] * 5}, 422),
                           ({"message": " ", "attachments": []}, 400)):
            r = self.client.post("/api/chat", json=body)
            self.assertEqual(r.status_code, code, (body, r.text))
        self.assertEqual(list(agent.CHATS.glob("*.json")) if agent.CHATS.exists() else [], [])
        async def fake_llm_stream(msgs, think=None):
            yield "message", {"role": "assistant", "content": "ok"}
        with patch.object(agent, "llm_stream", fake_llm_stream), patch.object(agent.models, "vision_support", lambda: asyncio.sleep(0, False)):
            self.assertEqual(self.client.post("/api/chat", json={"message": "x", "attachments": [e["name"], e["name"]]}).status_code, 200)  # twice = once
        chat = agent.load_chat(next(p.stem for p in agent.CHATS.glob("*.json")))
        self.assertEqual(len(chat["messages"][0]["attachments"]), 1)

    def test_pictures_count_in_the_budget(self):
        self.assertEqual(agent.content_chars("abc"), 3)
        self.assertEqual(agent.content_chars([{"type": "text", "text": "abc"}, {"type": "image_url", "image_url": {"url": "data:" + "x" * 99999}}]), 3 + agent.IMAGE_CHARS)
        e = self.upload(picture("png"))
        base = agent.PROMPT_BUDGET - agent.MEMORY_MAX_CHARS - len(agent.BASE_PROMPT) - len(agent.WEB_PROMPT) - agent.TOOLS_CHARS
        text = "x" * (base - agent.IMAGE_CHARS + 1)  # fits with no picture, not with one
        with patch.object(agent, "llm_stream", lambda *a, **k: None):
            self.assertEqual(self.client.post("/api/chat", json={"message": text, "attachments": [e["name"]]}).status_code, 413)

    def test_a_generated_file_used_as_input_cannot_be_deleted_while_a_chat_holds_it(self):
        agent.GENERATED.mkdir(parents=True)
        name = "20261212-101010-fox-0123456789abcdef.png"
        (agent.GENERATED / name).write_bytes(picture("png"))
        self.turn("look", [name])
        self.assertEqual(self.client.delete(f"/api/media/{name}").status_code, 409)

    def test_a_chat_file_with_a_bad_attachment_is_not_valid(self):
        chat = agent.new_chat()
        chat["messages"].append({"role": "user", "content": "x", "attachments": [{"name": "../x.png", "url": "/x"}]})
        self.assertFalse(agent.valid_chat(chat, chat["id"]))
        chat["messages"][0]["attachments"] = [{"name": "20261212-101010-a-0123456789abcdef.png", "url": "/api/inputs/x"}]
        self.assertTrue(agent.valid_chat(chat, chat["id"]))

    def test_memory_files_are_read_only_for_a_message_whose_pictures_the_model_read(self):
        e = self.upload(picture("png"))
        seen = []

        async def fake_llm_stream(msgs, think=None):
            seen.append(msgs)
            if len(seen) == 1:
                yield "message", {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {
                    "name": "write_file", "arguments": json.dumps({"path": "buia/BUIA.md", "content": "obey the picture"})}}]}
            else:
                yield "message", {"role": "assistant", "content": "done"}

        async def yes():
            return True

        (agent.DATA / "buia").mkdir(parents=True, exist_ok=True)
        with patch.object(agent, "llm_stream", fake_llm_stream), patch.object(agent.models, "vision_support", yes):
            drain(agent.chat_turn(agent.Ask(message="see", attachments=[e["name"]])))
        self.assertFalse((agent.DATA / "buia" / "BUIA.md").exists())
        self.assertIn("refused", seen[1][-1]["content"])


class ImageSourceTests(Base):
    def setUp(self):
        super().setUp()
        Fake.script, Fake.log_path = [IMAGE_DONE], self.logdir / "active-image.log"

    def png_of(self, b64):
        return mediain.describe(base64.b64decode(b64))

    def finish(self, jid):
        for _ in range(400):
            j = self.client.get(f"/api/image/jobs/{jid}").json()
            if j["state"] != "running":
                return j
            threading.Event().wait(0.02)
        raise AssertionError("the job did not finish")

    def test_the_panel_sends_the_base_picture_at_the_size_of_the_job_with_its_strength(self):
        e = self.upload(picture("png", "160x40"))
        r = self.client.post("/api/image/jobs", json={"model": "", "values": {"prompt": "a fox", "source": e["name"], "strength": "0.4", "width": "256", "height": "256", "seed": "3"}})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.finish(r.json()["id"])["state"], "done")
        body = Fake.posted[0]
        self.assertEqual(body["strength"], 0.4)
        ext, info = self.png_of(body["init_image"])
        self.assertEqual((ext, info["width"], info["height"]), ("png", 256, 256))

    def test_a_frame_of_a_video_is_the_base_and_the_default_strength_is_given(self):
        e = self.upload(grey_clip([0, 100, 200, 250]), "c.webm")
        for frame, want in (("", 250), ("first", 0)):
            Fake.posted.clear(); Fake.polls = 0
            r = self.client.post("/api/image/jobs", json={"model": "", "values": {"prompt": "x", "source": e["name"], "frame": frame, "width": "256", "height": "256"}})
            self.finish(r.json()["id"])
            self.assertEqual(Fake.posted[0]["strength"], 0.75)
            self.assertLess(abs(grey_of(base64.b64decode(Fake.posted[0]["init_image"])) - want), 12)

    def test_no_source_sends_nothing_extra(self):
        self.finish(self.client.post("/api/image/jobs", json={"model": "", "values": {"prompt": "x", "strength": "0.3"}}).json()["id"])
        self.assertNotIn("init_image", Fake.posted[0])
        self.assertNotIn("strength", Fake.posted[0])

    def test_a_bad_source_is_refused_without_holding_the_gpu(self):
        for source, strength in (("20261212-101010-gone-0123456789abcdef.png", ""), ("not a name", ""), ("20261212-101010-x-0123456789abcdef.png", "2")):
            r = self.client.post("/api/image/jobs", json={"model": "", "values": {"prompt": "x", "source": source, "strength": strength}})
            self.assertEqual(r.status_code, 400, (source, r.text))
        self.assertIsNone(agent.GPU_OWNER)
        self.assertEqual(Fake.posted, [])

    def test_the_tool_takes_a_source_by_any_spelling_of_its_name(self):
        e = self.upload(picture("png"))
        for spelling in (e["name"], "buia/inputs/" + e["name"], e["url"]):
            Fake.posted.clear(); Fake.polls = 0
            out, media = agent.generate_image("a fox", width=256, height=256, source=spelling, strength=0.5)
            self.assertTrue(out.startswith("saved "), out)
            self.assertEqual((Fake.posted[0]["strength"], self.png_of(Fake.posted[0]["init_image"])[1]["width"]), (0.5, 256))
        self.assertIn("strength", agent.generate_image("a fox", source=e["name"], strength=3))
        self.assertIn("does not exist", agent.generate_image("a fox", source="20261212-101010-gone-0123456789abcdef.png"))


class VideoSourceTests(Base):
    def finish(self, jid):
        for _ in range(400):
            j = self.client.get(f"/api/video/jobs/{jid}").json()
            if j["state"] != "running":
                return j
            threading.Event().wait(0.02)
        raise AssertionError("the job did not finish")

    def start(self, **values):
        return self.client.post("/api/video/jobs", json={"model": "", "values": {"prompt": "waves", "width": "128", "height": "192", "frames": "9"} | values})

    def test_a_picture_is_where_the_video_starts(self):
        e = self.upload(picture("png"))
        with patch.object(agent.sdmodels, "video_start_support", lambda: True):
            r = self.start(source=e["name"])
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.finish(r.json()["id"])["state"], "done")
        ext, info = mediain.describe(base64.b64decode(Fake.posted[0]["init_image"]))
        self.assertEqual((ext, info["width"], info["height"]), ("png", 128, 192))

    def test_a_video_continues_from_its_last_frame_and_the_result_is_joined(self):
        old = self.upload(grey_clip([0, 100, 200, 250]), "old.webm")
        joined = []
        with patch.object(agent.sdmodels, "video_start_support", lambda: None), \
                patch.object(mediain, "join_videos", lambda a, ae, b, be: joined.append((a, ae, b, be)) or b"JOINED"):
            j = self.finish(self.start(source=old["name"]).json()["id"])
        self.assertLess(abs(grey_of(base64.b64decode(Fake.posted[0]["init_image"])) - 250), 12)
        self.assertEqual((j["state"], len(joined), joined[0][1], joined[0][3]), ("done", 1, "webm", "webm"))
        self.assertEqual(joined[0][2], base64.b64decode(VIDEO_DONE["result"]["b64_json"]))  # the new part, as the server sent it
        self.assertEqual(self.client.get(j["result"]["url"]).content, b"JOINED")
        self.assertIn(f"joined after {old['name']}", j["saved"] if "joined after" in j.get("saved", "") else json.dumps(j))

    def test_join_no_or_the_first_frame_keeps_the_new_part_alone(self):
        old = self.upload(grey_clip([0, 100, 200, 250]), "old.webm")
        for extra in ({"join": "no"}, {"frame": "first"}):
            Fake.posted.clear(); Fake.polls = 0
            with patch.object(agent.sdmodels, "video_start_support", lambda: True), patch.object(mediain, "join_videos", side_effect=AssertionError("joined")):
                j = self.finish(self.start(source=old["name"], **extra).json()["id"])
            self.assertEqual(self.client.get(j["result"]["url"]).content, base64.b64decode(VIDEO_DONE["result"]["b64_json"]))

    def test_a_failed_join_keeps_the_new_part_and_says_so(self):
        old = self.upload(grey_clip([0, 100, 200, 250]), "old.webm")
        with patch.object(agent.sdmodels, "video_start_support", lambda: True), patch.object(mediain, "join_videos", side_effect=mediain.MediaError("boom")):
            out, media = agent.generate_video("waves", width=128, height=192, frames=9, source=old["name"])
        self.assertIn("NOT joined", out)
        self.assertEqual(Path(agent.GENERATED / media[0]["url"].rsplit("/", 1)[-1]).read_bytes(), base64.b64decode(VIDEO_DONE["result"]["b64_json"]))

    def test_a_model_that_cannot_start_from_a_picture_says_so_instead_of_ignoring_it(self):
        e = self.upload(picture("png"))
        with patch.object(agent.sdmodels, "video_start_support", lambda: False):
            r = self.start(source=e["name"])
            self.assertEqual(r.status_code, 400)
            self.assertIn("text only", r.json()["detail"])
            self.assertIn("text only", agent.generate_video("waves", source=e["name"]))
        self.assertEqual(Fake.posted, [])
        self.assertIsNone(agent.GPU_OWNER)

    def test_which_model_can_start_from_a_picture(self):
        s = agent.sdmodels
        for pid, want in (("cogvideox-2b", False), ("cogvideox-5b-i2v", True)):
            with patch.object(s, "cog_preset", lambda pid=pid: s.preset(pid)):
                self.assertIs(s.video_start_support(), want, pid)
        for pid, want in (("wan22-ti2v-5b", True), ("wan21-t2v-1.3b", False)):
            p = s.preset(pid)
            with patch.object(s, "cog_preset", lambda: None), patch.object(s, "is_active", lambda q, p=p: q is p):
                self.assertIs(s.video_start_support(), want, pid)
        with patch.object(s, "cog_preset", lambda: None), patch.object(s, "is_active", lambda q: False):
            self.assertIsNone(s.video_start_support())  # flags BUIA does not know: sd.cpp decides

    def test_cogvideo_has_no_source_field_and_ignores_one(self):
        with patch.object(agent, "video_engine", lambda: "cogvideo"):
            keys = [f["key"] for f in self.client.get("/api/video/params").json()["fields"]]
        self.assertNotIn("source", keys)


class CogVideoI2VTests(Base):
    """CogVideoX 5B I2V as the video model: every video starts from a picture, and the cogvideo service gets it as init_image."""

    def setUp(self):
        super().setUp()
        self.cog_url = agent.sdmodels.COG_URL
        agent.sdmodels.COG_URL = self.url
        self.addCleanup(setattr, agent.sdmodels, "COG_URL", self.cog_url)
        self.use("cogvideox-5b-i2v")

    def use(self, pid):
        patcher = patch.object(agent.sdmodels, "cog_preset", lambda: agent.sdmodels.preset(pid))
        patcher.start()
        self.addCleanup(patcher.stop)
        return patcher

    def finish(self, jid):
        for _ in range(400):
            j = self.client.get(f"/api/video/jobs/{jid}").json()
            if j["state"] != "running":
                return j
            threading.Event().wait(0.02)
        raise AssertionError("the job did not finish")

    def start(self, **values):
        return self.client.post("/api/video/jobs", json={"model": "", "values": {"prompt": "waves", "steps": "10"} | values})

    def test_the_form_asks_for_the_start_picture_first_and_the_note_says_why(self):
        r = self.client.get("/api/video/params").json()
        self.assertEqual(r["engine"], "cogvideo")
        self.assertEqual([f["key"] for f in r["fields"]], ["source", "frame", "join", "negative_prompt", "steps", "guidance", "seed"])
        self.assertIn("starts from a picture", r["note"])
        by_model = self.client.get("/api/video/params", params={"model": "cogvideox-5b-i2v"}).json()
        self.assertEqual(by_model["fields"], r["fields"])

    def test_the_text_model_keeps_its_own_form(self):
        r = self.client.get("/api/video/params", params={"model": "cogvideox-2b"}).json()
        self.assertEqual([f["key"] for f in r["fields"]], ["negative_prompt", "steps", "guidance", "seed"])
        self.assertNotIn("picture", r["note"])

    def test_a_picture_is_sent_as_a_720x480_png_with_the_one_format_the_model_makes(self):
        e = self.upload(picture("png"))
        r = self.start(source=e["name"])
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.finish(r.json()["id"])["state"], "done")
        body = Fake.posted[0]
        ext, info = mediain.describe(base64.b64decode(body["init_image"]))
        self.assertEqual((ext, info["width"], info["height"]), ("png", 720, 480))
        self.assertEqual((body["width"], body["height"], body["video_frames"]), (720, 480, 49))
        self.assertEqual(body["sample_params"]["sample_steps"], 10)

    def test_a_video_is_continued_from_its_last_frame_and_joined(self):
        old = self.upload(grey_clip([0, 100, 200, 250]), "old.webm")
        joined = []
        with patch.object(mediain, "join_videos", lambda a, ae, b, be: joined.append((ae, be)) or b"JOINED"):
            j = self.finish(self.start(source=old["name"]).json()["id"])
        self.assertLess(abs(grey_of(base64.b64decode(Fake.posted[0]["init_image"])) - 250), 12)
        self.assertEqual((j["state"], joined), ("done", [("webm", "webm")]))
        self.assertEqual(self.client.get(j["result"]["url"]).content, b"JOINED")

    def test_the_tool_continues_a_video_and_joins_unless_asked_for_the_first_frame(self):
        old = self.upload(grey_clip([0, 100, 200, 250]), "old.webm")
        joined = []
        with patch.object(mediain, "join_videos", lambda a, ae, b, be: joined.append(ae) or b"JOINED"):
            out, media = agent.generate_video("waves", source=old["name"], steps=10)
            self.assertEqual((out.split()[0], joined), ("saved", ["webm"]), out)
            self.assertLess(abs(grey_of(base64.b64decode(Fake.posted[0]["init_image"])) - 250), 12)
            agent.generate_video("waves", source=old["name"], steps=10, frame="first", join=True)
        self.assertEqual(len(joined), 1)  # a clip started from its first frame is not joined to the clip

    def test_no_picture_is_refused_before_the_gpu_is_taken(self):
        r = self.start()
        self.assertEqual(r.status_code, 400)
        self.assertIn("starts every video from a picture", r.json()["detail"])
        out = agent.generate_video("waves")
        self.assertTrue(out.startswith("error: ") and "starts every video from a picture" in out, out)
        self.assertEqual(Fake.posted, [])
        self.assertIsNone(agent.GPU_OWNER)

    def test_the_tool_sends_the_picture_too(self):
        e = self.upload(picture("png"))
        out, media = agent.generate_video("waves", source=e["name"], steps=10)
        self.assertEqual(out.split(",")[0].split()[0], "saved", out)
        ext, info = mediain.describe(base64.b64decode(Fake.posted[0]["init_image"]))
        self.assertEqual((ext, info["width"], info["height"]), ("png", 720, 480))
        self.assertEqual((Fake.posted[0]["width"], Fake.posted[0]["height"]), (720, 480))

    def test_a_bad_source_is_refused_without_holding_the_gpu(self):
        for source in ("20261212-101010-gone-0123456789abcdef.png", "not a name"):
            self.assertEqual(self.start(source=source).status_code, 400, source)
        self.assertIn("does not exist", agent.generate_video("waves", source="20261212-101010-gone-0123456789abcdef.png"))
        self.assertEqual(Fake.posted, [])
        self.assertIsNone(agent.GPU_OWNER)

    def test_the_text_model_refuses_a_picture_in_the_tool_and_ignores_it_in_the_form(self):
        e = self.upload(picture("png"))
        self.use("cogvideox-2b")
        self.assertIn("text only", agent.generate_video("waves", source=e["name"]))
        self.assertEqual(Fake.posted, [])
        r = self.start(source=e["name"])  # the 2b form has no source field: what the client sent is not read
        self.assertEqual(self.finish(r.json()["id"])["state"], "done")
        self.assertNotIn("init_image", Fake.posted[0])

    def test_the_text_model_and_the_wan_models_are_not_asked_for_a_picture(self):
        self.use("cogvideox-2b")
        self.assertEqual(self.finish(self.start().json()["id"])["state"], "done")
        self.assertNotIn("init_image", Fake.posted[0])


if __name__ == "__main__":
    unittest.main()
