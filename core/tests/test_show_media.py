"""Tests for show_media (agent/agent.py): finding pictures and clips in buia/ and vault/, the /api/files route that serves them,
and the chat turn that puts them in front of the user.

They need fastapi and httpx and skip without them. From core:  python -m unittest discover -s tests
"""
import asyncio
import importlib.util
import json
import os
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

if not all(importlib.util.find_spec(m) for m in ("fastapi", "httpx")):
    raise unittest.SkipTest("fastapi and httpx are not installed here; run these tests in the agent container")
from fastapi.testclient import TestClient  # noqa: E402
from test_video_api import TEST_VALUE, agent  # noqa: E402


def drain(response):
    async def go():
        return [chunk async for chunk in response.body_iterator]
    return asyncio.run(go())


class Base(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(agent.DATA / "buia", ignore_errors=True)
        shutil.rmtree(agent.DATA / "vault", ignore_errors=True)
        self.addCleanup(shutil.rmtree, agent.DATA / "buia", ignore_errors=True)
        self.addCleanup(shutil.rmtree, agent.DATA / "vault", ignore_errors=True)

    def put(self, path, age=0, data=b"bytes"):
        p = agent.DATA / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        os.utime(p, (1_000_000 - age, 1_000_000 - age))
        return p

    def shown(self, **args):
        out, media = agent.call_tool("show_media", args)
        self.assertEqual(out.splitlines()[1:], [agent.rel(agent.DATA / m["url"].removeprefix("/api/files/")) for m in media] if media else [])
        return [m["url"].removeprefix("/api/files/") for m in media]


class SearchTests(Base):
    def test_newest_first_across_both_roots_with_count_offset_and_the_limit(self):
        self.put("buia/generated/a.png", age=50)
        self.put("vault/trip/b.JPG", age=10)
        self.put("buia/inputs/c.webm", age=30)
        for i in range(4):
            self.put(f"vault/old/{i}.gif", age=100 + i)
        self.assertEqual(self.shown(), ["vault/trip/b.JPG"])
        self.assertEqual(self.shown(count=3), ["vault/trip/b.JPG", "buia/inputs/c.webm", "buia/generated/a.png"])
        self.assertEqual(self.shown(count=2, offset=1), ["buia/inputs/c.webm", "buia/generated/a.png"])
        self.assertEqual(len(self.shown(count=99)), agent.SHOW_MAX)
        self.assertIn("showing 1 of 7", agent.call_tool("show_media", {})[0])
        self.assertEqual(agent.call_tool("show_media", {"offset": 99}), ("nothing to show (7 matching pictures or videos)", []))

    def test_words_kind_path_and_mime(self):
        self.put("buia/generated/20261126-125126-a-metal-cat-2f15.png", age=1)
        self.put("buia/generated/20261126-130342-a-metal-cat-animated-32c1.webm", age=2)
        self.put("vault/Holidays/Cat.jpeg", age=3)
        self.put("vault/Holidays/dog.mov", age=4)
        self.put("vault/Holidays/note.md")
        self.assertEqual(len(self.shown(query="CAT metal", count=4)), 2)
        self.assertEqual(self.shown(query="holidays", kind="video", count=4), ["vault/Holidays/dog.mov"])
        self.assertEqual(self.shown(query="cat", kind="image", count=4),
                         ["buia/generated/20261126-125126-a-metal-cat-2f15.png", "vault/Holidays/Cat.jpeg"])
        self.assertEqual(self.shown(path="vault/Holidays", count=4), ["vault/Holidays/Cat.jpeg", "vault/Holidays/dog.mov"])
        self.assertEqual(self.shown(path="vault/Holidays/dog.mov"), ["vault/Holidays/dog.mov"])
        self.assertEqual(self.shown(path="vault/Holidays/note.md"), [])
        self.assertEqual(agent.call_tool("show_media", {"path": "vault/Holidays/Cat.jpeg"})[1],
                         [{"url": "/api/files/vault/Holidays/Cat.jpeg", "mime": "image/jpeg", "prompt": "Cat.jpeg"}])

    def test_random_draws_from_every_match(self):
        for i in range(6):
            self.put(f"vault/{i}.png", age=i)
        self.assertEqual(len(set(self.shown(random=True, count=4, query="vault"))), 4)
        self.assertEqual(len(set(self.shown(random="true", count=4))), 4)
        with patch.object(agent.secrets.SystemRandom, "sample", lambda self, found, n: sorted(found)[-n:]):
            self.assertEqual(self.shown(random=True), ["vault/5.png"])
            self.assertEqual(self.shown(random="true"), ["vault/5.png"])
            self.assertEqual(self.shown(random="false"), ["vault/0.png"])

    def test_hidden_protected_linked_and_repo_files_are_not_offered(self):
        self.put("buia/.secret/a.png")
        self.put("buia/.hidden.png")
        self.put("buia/templates/a.png")
        self.put("buia/clone/setup.ps1")
        self.put("buia/clone/docker-compose.yml")
        self.put("buia/clone/a.png")
        self.put("vault/.obsidian/a.png")
        self.put("vault/name~1/a.png")
        self.put("buia/assets/banner.png", age=5)
        self.put("buia/site/hero.png", age=6)
        self.put("vault/assets/mine.png", age=7)
        outside = self.put("elsewhere.png")
        self.addCleanup(outside.unlink)
        try:
            (agent.DATA / "vault" / "link.png").symlink_to(outside)
        except OSError:
            pass  # Windows without the right to make links
        self.assertEqual(self.shown(count=4), ["vault/assets/mine.png"])
        self.assertEqual(self.shown(path="buia", count=4), [])  # naming the root is not naming the repo's art
        self.assertEqual(self.shown(path="buia/assets"), ["buia/assets/banner.png"])
        for path in ("buia/.hidden.png", "buia/.secret", "buia/templates/a.png", "buia/clone/a.png", "vault/.obsidian/a.png",
                     "elsewhere.png", "vault/../elsewhere.png", "vault/missing"):
            out, media = agent.call_tool("show_media", {"path": path})
            self.assertTrue(out.startswith("error:"), (path, out))
            self.assertEqual(media, [])

    def test_bad_kind(self):
        self.assertEqual(agent.call_tool("show_media", {"kind": "photo"}), ("error: kind must be image or video", []))


class RouteTests(Base):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(agent.app, base_url="http://localhost")  # test host is loopback; DevSkim: ignore DS162092
        if cls.client.post("/api/login", json={"password": TEST_VALUE}).status_code != 200:
            raise RuntimeError("test login failed")

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_an_odd_name_round_trips_from_the_tool_to_the_bytes(self):
        self.put("vault/My Photos #1/città 100%.jpg", data=b"0123456789")
        url = agent.call_tool("show_media", {})[1][0]["url"]
        r = self.client.get(url)
        self.assertEqual((r.status_code, r.content), (200, b"0123456789"))
        self.assertEqual(r.headers["content-type"], "image/jpeg")
        self.assertEqual(r.headers["x-content-type-options"], "nosniff")
        part = self.client.get(url, headers={"range": "bytes=2-4"})  # a video is seeked with ranges
        self.assertEqual((part.status_code, part.content), (206, b"234"))

    def test_only_media_the_file_tools_may_read(self):
        for path in ("vault/note.md", "buia/.env", "buia/.hidden.png", "buia/templates/a.png", "vault/.obsidian/a.png",
                     "buia/clone/setup.ps1", "buia/clone/docker-compose.yml", "buia/clone/a.png", "outside.png"):
            self.put(path)
        self.addCleanup((agent.DATA / "outside.png").unlink)
        for path in ("vault/note.md", "buia/.env", "buia/.hidden.png", "buia/templates/a.png", "vault/.obsidian/a.png",
                     "buia/clone/a.png", "outside.png", "vault/%2e%2e/outside.png", "vault/..%2f..%2fetc/x.png",
                     "%2fetc%2fhostname", "vault/missing.png", "vault"):
            self.assertEqual(self.client.get(f"/api/files/{path}").status_code, 404, path)

    def test_it_needs_the_login(self):
        self.put("vault/a.png")
        with TestClient(agent.app, base_url="http://localhost") as stranger:  # test host is loopback; DevSkim: ignore DS162092
            self.assertEqual(stranger.get("/api/files/vault/a.png").status_code, 401)


class ChatTests(Base):
    def test_a_turn_shows_the_file_saves_it_and_replays_the_call(self):
        self.put("buia/generated/20261226-075310-a-lighthouse-3fcf.png")
        seen = []

        async def fake_llm_stream(msgs, think=None):
            seen.append(json.loads(json.dumps(msgs)))
            if msgs[-1]["role"] == "user" and len(seen) == 1:
                yield "message", {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "show_media", "arguments": '{"random": true}'}}]}
            else:
                yield "delta", "Here."
                yield "message", {"role": "assistant", "content": "Here."}

        agent.ACTIVE_CHATS.clear()
        with agent.GPU_LOCK:
            agent.GPU_OWNER = None
        with patch.object(agent, "llm_stream", fake_llm_stream):
            events = [json.loads(e.removeprefix("data: ")) for e in drain(agent.chat_turn(agent.Ask(message="a random image")))]
            chat_id = events[0]["id"]
            media = {"url": "/api/files/buia/generated/20261226-075310-a-lighthouse-3fcf.png", "mime": "image/png",
                     "prompt": "20261226-075310-a-lighthouse-3fcf.png"}
            self.assertEqual([e for e in events if e["type"] == "media"], [{"type": "media", **media}])
            self.assertEqual(agent.load_chat(chat_id)["messages"][-1]["media"], [media])
            drain(agent.chat_turn(agent.Ask(message="again", chat_id=chat_id)))
        replay = seen[-1]
        self.assertEqual([c["function"]["name"] for m in replay for c in m.get("tool_calls") or []], ["show_media"])
        self.assertTrue(next(m for m in replay if m["role"] == "tool")["content"].startswith("showing 1 of 1"))
        self.assertIn(Path(media["url"]).name, agent.chat_media_references()[0])  # shown in a chat: the gallery keeps it

    def test_names_from_the_disk_make_memory_read_only_and_a_miss_is_not_replayed(self):
        self.assertTrue(agent.taints("show_media", "{}"))
        turn = [{"role": "user", "content": "show"},
                {"role": "assistant", "content": "None.", "trace": [{"tool": "show_media", "args": {}, "result": "nothing to show (0)"}]}]
        self.assertEqual([m["role"] for m in agent.history_for_model(turn)], ["user", "assistant"])


if __name__ == "__main__":
    unittest.main()
