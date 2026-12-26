"""sdmodels.py against a fake Hugging Face (httpx.MockTransport): the repo tree, file info, the resumable download, the progress
bookkeeping and every /api/sd endpoint. No network, no GPU.
Run: python -m unittest discover -s tests"""
import asyncio
import hashlib
import json
import os
import re
import struct
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import unquote

from test_sd_custom import HAVE, fake_header, httpx, load_sdmodels

MB = 1024 * 1024


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Hub:
    """A fake Hugging Face plus a fake sd-server. files: {(repo, path): bytes}."""

    def __init__(self, files=None):
        self.files = dict(files or {})
        self.fake_size = {}      # (repo, path) -> size to list instead of len(data) (nothing is served for it)
        self.oid = {}            # (repo, path) -> checksum to list instead of the real one
        self.lfs = True          # False: list files without an lfs block, like small non-LFS files
        self.status = {}         # "tree" | "info" | "file" | "caps" -> status code forced for that kind of request
        self.honour_range = True
        self.cut = None          # serve only this many bytes of a file
        self.down = False        # every request raises ConnectError
        self.caps = {"model": {"stem": "some-model"}}
        self.caps_raw = None     # bytes served instead of the capabilities JSON
        self.redirect = set()    # kinds ("tree", "info", "file") answered with a 307 to the same URL plus ?r=1 first, as Hugging Face does for renamed repos and CDN files
        self.requests = []
        self.real = httpx.AsyncClient

    def size(self, key):
        return self.fake_size.get(key, len(self.files[key]))

    def entry(self, key):
        e = {"type": "file", "path": key[1], "size": self.size(key)}
        if self.lfs:
            e["lfs"] = {"size": self.size(key), "oid": self.oid.get(key, sha(self.files[key]))}
        return e

    def handler(self, request):
        self.requests.append(request)
        if self.down:
            raise httpx.ConnectError("down", request=request)
        raw, _, _ = request.url.raw_path.decode().partition("?")
        path = unquote(raw)
        kind = "tree" if path.endswith("/tree/main") else "info" if path.endswith("/paths-info/main") else "file" if "/resolve/main/" in path else None
        if kind in self.redirect and request.url.params.get("r") != "1":
            return httpx.Response(307, headers={"location": str(request.url.copy_add_param("r", "1"))})
        if path.startswith("/sdcpp/v1/capabilities"):
            if self.status.get("caps"):
                return httpx.Response(self.status["caps"])
            return httpx.Response(200, content=self.caps_raw if self.caps_raw is not None else json.dumps(self.caps).encode())
        if m := re.fullmatch(r"/api/models/([^/]+/[^/]+)/tree/main", path):
            if code := self.status.get("tree"):
                return httpx.Response(code)
            items = [self.entry(k) for k in self.files if k[0] == m.group(1)]
            return httpx.Response(200, json=[{"type": "directory", "path": "somedir"}] + items)
        if m := re.fullmatch(r"/api/models/([^/]+/[^/]+)/paths-info/main", path):
            if code := self.status.get("info"):
                return httpx.Response(code)
            want = json.loads(request.content)["paths"]
            return httpx.Response(200, json=[self.entry((m.group(1), p)) for p in want if (m.group(1), p) in self.files])
        if m := re.fullmatch(r"/([^/]+/[^/]+)/resolve/main/(.+)", path):
            if code := self.status.get("file"):
                return httpx.Response(code)
            data = self.files[(m.group(1), m.group(2))]
            rng = request.headers.get("range")
            if rng and self.honour_range:
                lo, hi = re.fullmatch(r"bytes=(\d+)-(\d*)", rng).groups()
                data = data[int(lo):(int(hi) + 1 if hi else None)]
                code = 206
            else:
                code = 200
            if self.cut is not None:
                data = data[:self.cut]
            return httpx.Response(code, content=data)
        return httpx.Response(404)

    def patched(self, sd):
        return mock.patch.object(sd.httpx, "AsyncClient", lambda **kw: self.real(transport=httpx.MockTransport(self.handler), **kw))

    def files_requested(self):
        return [r.url.raw_path.decode() for r in self.requests]


@unittest.skipUnless(HAVE, "needs fastapi and httpx")
class HubCase(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.sd = load_sdmodels()

    def setUp(self):
        sd = self.sd
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.patch(sd, "SD_DIR", self.root)
        self.patch(sd, "ENGINE_FILE", self.root / "active-video.engine")
        self.patch(sd, "CUSTOM_FILE", self.root / "custom.json")
        self.patch(sd, "_VRAM", 8192)
        presets = list(sd.PRESETS)
        self.addCleanup(lambda: sd.PRESETS.__setitem__(slice(None), presets))
        sd.RUN.clear()
        self.addCleanup(sd.RUN.clear)
        self.hub = Hub()
        cm = self.hub.patched(sd)
        cm.start()
        self.addCleanup(cm.stop)

    def patch(self, *a, **kw):
        p = mock.patch.object(*a, **kw)
        v = p.start()
        self.addCleanup(p.stop)
        return v

    def add_preset(self, pid="t", files=(("o/r", "a.bin"),), kind="image", args="-m /models/a.bin", **extra):
        p = {"id": pid, "kind": kind, "name": "T", "note": "n", "files": list(files), "args": args, **extra}
        self.sd.PRESETS.append(p)
        return p

    def free_disk(self, free):
        return self.patch(self.sd.shutil, "disk_usage", return_value=types.SimpleNamespace(free=free))

    async def raises(self, code, coro, text=""):
        with self.assertRaises(self.sd.HTTPException) as e:
            await coro
        self.assertEqual(e.exception.status_code, code)
        self.assertIn(text, e.exception.detail)
        return e.exception


class RepoTreeTests(HubCase):
    async def test_the_tree_lists_files_only_and_asks_for_the_whole_repo(self):
        self.hub.files = {("o/r", "a/b.gguf"): b"12345", ("o/r", "c.txt"): b"x", ("other/r", "z"): b"1"}
        tree = await self.sd.fetch_tree("o/r")
        self.assertEqual(sorted(it["path"] for it in tree), ["a/b.gguf", "c.txt"])
        req = self.hub.requests[0]
        self.assertEqual(req.method, "GET")
        self.assertEqual(req.url.path, "/api/models/o/r/tree/main")
        self.assertEqual(req.url.params["recursive"], "true")

    async def test_the_token_header_goes_to_every_hub_call(self):
        self.patch(self.sd.models, "_hf_headers", lambda: {"Authorization": "Bearer t0k"})
        self.hub.files = {("o/r", "m.bin"): b"abc"}
        await self.sd.fetch_tree("o/r")
        await self.sd.infos({"files": [("o/r", "m.bin")]})
        self.assertEqual([r.headers["authorization"] for r in self.hub.requests], ["Bearer t0k"] * 2)

    async def test_hub_errors_become_the_right_http_errors(self):
        for code, want, text in ((401, 403, "HF_TOKEN"), (403, 403, "gated or private"), (404, 404, "o/r not found")):
            with self.subTest(code=code):
                self.hub.status["tree"] = code
                await self.raises(want, self.sd.fetch_tree("o/r"), text)
        self.hub.status["tree"] = None
        self.hub.down = True
        await self.raises(502, self.sd.fetch_tree("o/r"), "Hugging Face unreachable")

    async def test_a_failing_hub_is_a_502_not_an_unhandled_error(self):
        for code in (429, 500, 503):
            with self.subTest(code=code):
                self.hub.status["tree"] = code
                await self.raises(502, self.sd.fetch_tree("o/r"), str(code))

    async def test_redirects_are_followed_by_every_hub_call(self):
        self.hub.redirect = {"tree", "info", "file"}
        raw = json.dumps(fake_header("sd15")).encode()
        blob = struct.pack("<Q", len(raw)) + raw
        self.hub.files = {("o/r", "m.safetensors"): blob}
        self.assertEqual([it["path"] for it in await self.sd.fetch_tree("o/r")], ["m.safetensors"])
        self.assertEqual((await self.sd.infos({"files": [("o/r", "m.safetensors")]}))[0]["size"], len(blob))
        self.assertEqual((await self.sd.read_checkpoint("o/r", "m.safetensors"))["family"], "sd15")
        d = self.root / "m.safetensors"
        await self.sd.fetch_file("o/r", "m.safetensors", d, {"size": len(blob), "sha256": None}, lambda n: None)
        self.assertEqual(d.read_bytes(), blob)
        self.assertEqual(sum(r.url.params.get("r") == "1" for r in self.hub.requests), 4)

    async def test_the_tree_is_cached_for_ten_minutes_per_repo(self):
        calls = []

        async def cached(key, ttl, fn):
            calls.append((key, ttl))
            return await fn()
        self.patch(self.sd.models, "cached", cached)
        self.hub.files = {("o/r", "a"): b"1"}
        await self.sd.repo_tree("o/r")
        self.assertEqual(calls, [(("sd-tree", "o/r"), 600)])


class FileInfoTests(HubCase):
    async def test_size_and_checksum_come_from_the_lfs_block(self):
        self.hub.files = {("o/r", "d/m.gguf"): b"x" * 10}
        self.hub.oid[("o/r", "d/m.gguf")] = "abc"
        async with httpx.AsyncClient() as c:
            self.assertEqual(await self.sd.file_info(c, "o/r", "d/m.gguf"), {"size": 10, "sha256": "abc"})
        req = self.hub.requests[0]
        self.assertEqual((req.method, req.url.path), ("POST", "/api/models/o/r/paths-info/main"))
        self.assertEqual(json.loads(req.content), {"paths": ["d/m.gguf"]})

    async def test_a_file_without_lfs_has_a_size_and_no_checksum_and_nothing_gives_zero(self):
        self.hub.files = {("o/r", "small.json"): b"{}"}
        self.hub.lfs = False
        async with httpx.AsyncClient() as c:
            self.assertEqual(await self.sd.file_info(c, "o/r", "small.json"), {"size": 2, "sha256": None})
            self.hub.fake_size[("o/r", "small.json")] = 0
            self.assertEqual(await self.sd.file_info(c, "o/r", "small.json"), {"size": 0, "sha256": None})

    async def test_errors(self):
        self.hub.files = {("o/r", "m"): b"1"}
        async with httpx.AsyncClient() as c:
            for code, want, text in ((401, 403, "HF_TOKEN"), (403, 403, "gated"), (404, 404, "m not found in o/r")):
                with self.subTest(code=code):
                    self.hub.status["info"] = code
                    await self.raises(want, self.sd.file_info(c, "o/r", "m"), text)
            self.hub.status["info"] = None
            await self.raises(404, self.sd.file_info(c, "o/r", "missing"), "missing not found in o/r")  # 200 with an empty list
            self.hub.status["info"] = 500
            with self.assertRaises(httpx.HTTPStatusError):
                await self.sd.file_info(c, "o/r", "m")

    async def test_infos_asks_for_each_file_of_its_own_repo_in_order(self):
        self.hub.files = {("a/x", "one"): b"1", ("b/y", "dir/two"): b"22", ("a/x", "three"): b"333"}
        p = {"files": [("a/x", "one"), ("b/y", "dir/two", "custom/two"), ("a/x", "three")]}
        got = await self.sd.infos(p)
        self.assertEqual([i["size"] for i in got], [1, 2, 3])
        self.assertEqual(sorted(r.url.path for r in self.hub.requests),
                         ["/api/models/a/x/paths-info/main"] * 2 + ["/api/models/b/y/paths-info/main"])

    async def test_infos_turns_network_and_status_errors_into_502(self):
        self.hub.files = {("o/r", "m"): b"1"}
        self.hub.down = True
        await self.raises(502, self.sd.infos({"files": [("o/r", "m")]}), "Hugging Face unreachable")
        self.hub.down = False
        self.hub.status["info"] = 500
        await self.raises(502, self.sd.infos({"files": [("o/r", "m")]}), "Hugging Face unreachable")


class FetchFileTests(HubCase):
    DATA = bytes(range(256)) * (2 * 4096 + 640) + b"tail"  # 2.5 MB: three chunks of the 1 MB read size

    def setUp(self):
        super().setUp()
        self.data = self.DATA
        self.key = ("o/r", "dir/m.gguf")
        self.hub.files[self.key] = self.data
        self.d = self.root / "dir" / "m.gguf"
        self.part = self.root / "dir" / "m.gguf.part"
        self.progress = []

    def info(self, **kw):
        return {"size": len(self.data), "sha256": sha(self.data), **kw}

    async def fetch(self, info=None, path="dir/m.gguf"):
        await self.sd.fetch_file("o/r", path, self.d, info or self.info(), self.progress.append)

    def ranges(self):
        return [r.headers.get("range") for r in self.hub.requests]

    async def test_a_download_is_complete_verified_and_counted(self):
        await self.fetch()
        self.assertEqual(self.d.read_bytes(), self.data)
        self.assertFalse(self.part.exists())
        self.assertEqual(self.progress, [0, MB, 2 * MB, len(self.data)])
        self.assertEqual(self.ranges(), [None])
        self.assertEqual(self.hub.requests[0].url.raw_path, b"/o/r/resolve/main/dir/m.gguf")

    async def test_the_folders_of_the_file_are_created(self):
        self.d = self.root / "a" / "b" / "m.gguf"
        await self.fetch()
        self.assertEqual(self.d.read_bytes(), self.data)

    async def test_the_path_is_percent_encoded(self):
        self.hub.files[("o/r", "dir/a b%c+d.gguf")] = b"zz"
        self.data = b"zz"
        await self.fetch(path="dir/a b%c+d.gguf")
        self.assertEqual(self.hub.requests[0].url.raw_path, b"/o/r/resolve/main/dir/a%20b%25c%2Bd.gguf")

    async def test_the_token_and_the_range_are_sent_together(self):
        self.patch(self.sd.models, "_hf_headers", lambda: {"Authorization": "Bearer t0k"})
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(self.data[:1000])
        await self.fetch()
        req = self.hub.requests[0]
        self.assertEqual((req.headers["authorization"], req.headers["range"]), ("Bearer t0k", "bytes=1000-"))

    async def test_a_partial_file_is_continued_and_the_checksum_covers_it(self):
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(self.data[:1000])
        await self.fetch()
        self.assertEqual(self.ranges(), ["bytes=1000-"])
        self.assertEqual(self.d.read_bytes(), self.data)
        self.assertEqual(self.progress[0], 1000)
        self.assertEqual(self.progress[-1], len(self.data))

    async def test_a_corrupt_partial_file_fails_the_checksum_and_is_removed(self):
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(b"\xff" * 1000)
        with self.assertRaisesRegex(RuntimeError, "m.gguf: checksum mismatch"):
            await self.fetch()
        self.assertFalse(self.part.exists())
        self.assertFalse(self.d.exists())

    async def test_a_server_that_ignores_range_restarts_the_file(self):
        self.hub.honour_range = False
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(self.data[:1000])
        await self.fetch()
        self.assertEqual(self.d.read_bytes(), self.data)  # not the first 1000 bytes twice
        self.assertEqual(self.progress[-1], len(self.data))

    async def test_a_partial_file_bigger_than_the_file_is_thrown_away(self):
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(self.data + b"junk")
        await self.fetch()
        self.assertEqual(self.ranges(), [None])
        self.assertEqual(self.d.read_bytes(), self.data)
        self.assertEqual(self.progress[0], 0)

    async def test_a_part_that_is_already_complete_needs_no_request(self):
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(self.data)
        await self.fetch()
        self.assertEqual(self.hub.requests, [])
        self.assertEqual(self.d.read_bytes(), self.data)
        self.assertEqual(self.progress, [len(self.data)])

    async def test_a_complete_part_with_the_wrong_content_is_removed(self):
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(b"x" * len(self.data))
        with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
            await self.fetch()
        self.assertEqual((self.part.exists(), self.d.exists(), self.hub.requests), (False, False, []))

    async def test_wrong_bytes_from_the_server_fail_the_checksum_and_leave_no_file(self):
        self.hub.files[self.key] = b"y" * len(self.data)
        with self.assertRaisesRegex(RuntimeError, r"m.gguf: checksum mismatch \(partial file removed; try again\)"):
            await self.fetch()
        self.assertEqual((self.part.exists(), self.d.exists()), (False, False))

    async def test_without_a_known_checksum_only_the_size_is_checked(self):
        self.hub.files[self.key] = b"y" * len(self.data)
        await self.fetch(self.info(sha256=None))
        self.assertEqual(self.d.read_bytes(), b"y" * len(self.data))

    async def test_a_short_download_keeps_the_part_and_the_next_try_continues_it(self):
        self.hub.cut = 10
        with self.assertRaisesRegex(RuntimeError, rf"m.gguf: got 10 of {len(self.data)} bytes \(the partial file is kept; Download continues it\)"):
            await self.fetch()
        self.assertEqual((self.part.stat().st_size, self.d.exists()), (10, False))
        self.hub.cut = None
        self.hub.requests.clear()
        await self.fetch()
        self.assertEqual(self.ranges(), ["bytes=10-"])
        self.assertEqual(self.d.read_bytes(), self.data)

    async def test_a_download_that_is_too_long_is_an_error_too(self):
        with self.assertRaisesRegex(RuntimeError, "got"):
            await self.fetch(self.info(size=len(self.data) - 1, sha256=None))
        self.assertFalse(self.d.exists())

    async def test_statuses(self):
        for code, text in ((401, "HTTP 401 from Hugging Face: gated repo? set HF_TOKEN in .env"), (403, "HTTP 403 from Hugging Face: gated repo? set HF_TOKEN in .env"),
                           (404, "HTTP 404 from Hugging Face"), (416, "HTTP 416 from Hugging Face"), (500, "HTTP 500 from Hugging Face")):
            with self.subTest(code=code):
                self.hub.status["file"] = code
                with self.assertRaises(RuntimeError) as e:
                    await self.fetch()
                self.assertEqual(str(e.exception), text)
                self.assertFalse(self.part.exists())

    async def test_a_206_without_a_part_file_is_accepted_like_a_200(self):
        self.hub.honour_range = False
        await self.fetch()
        self.assertEqual(self.d.read_bytes(), self.data)


class FetchAllTests(HubCase):
    def preset(self):
        return self.add_preset("t", files=[("o/r", "a.bin"), ("o/r", "b.bin"), ("o/r", "c.bin")])

    def infs(self, *sizes):
        return [{"size": n, "sha256": None} for n in sizes]

    async def test_files_on_disk_count_and_the_next_ones_continue_the_total(self):
        p, seen = self.preset(), []
        (self.root / "a.bin").write_bytes(b"a" * 10)
        run = {"state": "downloading", "done": 0}
        self.sd.RUN["t"] = run

        async def fake(repo, path, d, info, progress):
            progress(5)
            seen.append((path, run["done"]))
            d.write_bytes(b"x" * info["size"])
            progress(info["size"])
        with mock.patch.object(self.sd, "fetch_file", fake):
            await self.sd.fetch_all(p, self.infs(10, 20, 30), run)
        self.assertEqual(seen, [("b.bin", 15), ("c.bin", 35)])
        self.assertEqual(run["done"], 60)
        self.assertNotIn("t", self.sd.RUN)  # finished: the files on disk are the state

    async def test_a_finished_run_does_not_remove_a_newer_one(self):
        p = self.preset()
        for n in "abc":
            (self.root / f"{n}.bin").write_bytes(b"1")
        newer = {"state": "downloading", "done": 0}
        self.sd.RUN["t"] = newer
        await self.sd.fetch_all(p, self.infs(1, 1, 1), {"state": "downloading", "done": 0})
        self.assertIs(self.sd.RUN["t"], newer)

    async def test_a_failure_is_shown_in_the_run_and_the_run_stays(self):
        p = self.preset()
        run = {"state": "downloading", "done": 0}
        self.sd.RUN["t"] = run

        async def boom(*a):
            raise RuntimeError("x" * 500)
        with mock.patch.object(self.sd, "fetch_file", boom):
            await self.sd.fetch_all(p, self.infs(1, 1, 1), run)
        self.assertIs(self.sd.RUN["t"], run)
        self.assertEqual(run["state"], "failed")
        self.assertEqual(run["message"], ("RuntimeError: " + "x" * 500)[:300])

    async def test_a_failure_of_an_older_run_leaves_the_newer_one_alone(self):
        p = self.preset()
        newer = {"state": "downloading", "done": 0}
        self.sd.RUN["t"] = newer
        old = {"state": "downloading", "done": 0}

        async def boom(*a):
            raise ValueError("late")
        with mock.patch.object(self.sd, "fetch_file", boom):
            await self.sd.fetch_all(p, self.infs(1, 1, 1), old)
        self.assertEqual((newer["state"], old["state"]), ("downloading", "downloading"))

    async def test_a_cancel_removes_the_run_and_passes_the_cancellation_on(self):
        p = self.preset()
        run = {"state": "downloading", "done": 0}
        self.sd.RUN["t"] = run

        async def forever(*a):
            await asyncio.sleep(30)
        with mock.patch.object(self.sd, "fetch_file", forever):
            task = asyncio.create_task(self.sd.fetch_all(p, self.infs(1, 1, 1), run))
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertNotIn("t", self.sd.RUN)

    async def test_a_cancel_of_an_older_run_leaves_the_newer_one_alone(self):
        p = self.preset()
        newer = {"state": "downloading", "done": 0}
        self.sd.RUN["t"] = newer

        async def forever(*a):
            await asyncio.sleep(30)
        with mock.patch.object(self.sd, "fetch_file", forever):
            task = asyncio.create_task(self.sd.fetch_all(p, self.infs(1, 1, 1), {"state": "downloading"}))
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertIs(self.sd.RUN["t"], newer)

    async def test_real_downloads_end_to_end(self):
        self.hub.files = {("o/r", "a.bin"): b"A" * 5, ("o/r", "b.bin"): b"B" * 7, ("o/r", "c.bin"): b"C" * 9}
        p = self.preset()
        run = {"state": "downloading", "done": 0}
        self.sd.RUN["t"] = run
        infs = [{"size": len(v), "sha256": sha(v)} for v in self.hub.files.values()]
        await self.sd.fetch_all(p, infs, run)
        self.assertEqual([(self.root / n).read_bytes() for n in ("a.bin", "b.bin", "c.bin")], [b"A" * 5, b"B" * 7, b"C" * 9])
        self.assertEqual(run["done"], 21)


class ServerStateTests(HubCase):
    async def test_up_with_the_model_stem(self):
        self.assertEqual(await self.sd.server_state("image"), {"up": True, "model": "some-model"})
        req = self.hub.requests[0]
        self.assertEqual((str(req.url.host), req.url.port, req.url.path), ("sd", 1234, "/sdcpp/v1/capabilities"))

    async def test_each_kind_asks_its_own_server(self):
        await self.sd.server_state("video")
        self.assertEqual(self.hub.requests[0].url.host, "sd-video")

    async def test_video_goes_to_cogvideo_while_it_is_the_engine(self):
        cog = self.sd.preset("cogvideox-2b")
        for f in cog["files"]:
            self.sd.dest(f).parent.mkdir(parents=True, exist_ok=True)
            self.sd.dest(f).write_text("x")
        self.sd.ENGINE_FILE.write_text("cogvideox-2b\n")
        await self.sd.server_state("video")
        await self.sd.server_state("image")
        self.assertEqual([r.url.host for r in self.hub.requests], ["cogvideo", "sd"])

    async def test_the_cogvideo_model_is_named_after_the_preset_in_use(self):
        for pid, name in (("cogvideox-2b", "CogVideoX-2b"), ("cogvideox-5b-i2v", "CogVideoX-5b-I2V")):
            for f in self.sd.preset(pid)["files"]:
                self.sd.dest(f).parent.mkdir(parents=True, exist_ok=True)
                self.sd.dest(f).write_text("x")
            self.sd.ENGINE_FILE.write_text(pid + "\n")
            self.assertEqual(await self.sd.server_state("video"), {"up": True, "model": name})

    async def test_no_model_name_down_and_garbage_are_all_handled(self):
        self.hub.caps = {}
        self.assertEqual(await self.sd.server_state("image"), {"up": True, "model": None})
        self.hub.caps = {"model": None}
        self.assertEqual(await self.sd.server_state("image"), {"up": True, "model": None})
        self.hub.caps_raw = b"<html>not json</html>"
        self.assertEqual(await self.sd.server_state("image"), {"up": False})
        self.hub.down = True
        self.assertEqual(await self.sd.server_state("image"), {"up": False})


class ViewTests(HubCase):
    def test_a_file_is_named_by_its_own_path_or_by_the_end_of_its_repo_path(self):
        self.assertEqual(self.sd.file_name(("o/r", "dir/sub/a.bin")), "a.bin")
        self.assertEqual(self.sd.file_name(("o/r", "a.bin")), "a.bin")
        self.assertEqual(self.sd.file_name(("o/r", "dir/a.bin", "custom/b.bin")), "custom/b.bin")

    async def test_a_model_on_disk_needs_no_hub_request(self):
        p = self.add_preset(files=[("o/r", "a.bin"), ("o/r", "d/b.bin", "custom/b.bin")])
        (self.root / "a.bin").write_bytes(b"1" * 1500000)
        (self.root / "custom").mkdir()
        (self.root / "custom" / "b.bin").write_bytes(b"2" * 600000)
        v = await self.sd.view(p)
        self.assertEqual(self.hub.requests, [])
        self.assertEqual((v["ready"], v["size_mb"], v["files"]), (True, 2, [{"name": "a.bin", "have": True}, {"name": "custom/b.bin", "have": True}]))
        self.assertEqual((v["id"], v["kind"], v["name"], v["note"], v["fit"]), ("t", "image", "T", "n", None))
        self.assertEqual((v["state"], v["done"], v["total"], v["message"], v["disk_ok"]), (None, 0, None, None, True))

    async def test_missing_files_take_their_sizes_from_the_hub_and_the_cache(self):
        keys = []

        async def cached(key, ttl, fn):
            keys.append((key, ttl))
            return await fn()
        self.patch(self.sd.models, "cached", cached)
        self.hub.files = {("o/r", "a.bin"): b"1", ("o/r", "b.bin"): b"2"}
        self.hub.fake_size = {("o/r", "a.bin"): 3 * MB, ("o/r", "b.bin"): 5 * MB}
        p = self.add_preset(files=[("o/r", "a.bin"), ("o/r", "b.bin")])
        (self.root / "a.bin").write_bytes(b"1" * MB)
        v = await self.sd.view(p)
        self.assertEqual((v["ready"], v["size_mb"]), (False, 6))  # the 1 MB on disk plus 5 MB to fetch: the disk wins for a present file
        self.assertEqual(keys[0], (("sd-info", "t"), 600))
        self.assertEqual([f["have"] for f in v["files"]], [True, False])

    async def test_hub_trouble_only_leaves_the_size_unknown(self):
        p = self.add_preset()
        self.hub.status["info"] = 500
        v = await self.sd.view(p)
        self.assertEqual((v["size_mb"], v["ready"], v["disk_ok"]), (None, False, True))
        self.hub.status["info"] = 404
        v = await self.sd.view(p)
        self.assertEqual((v["size_mb"], v["disk_ok"]), (None, True))

    async def test_the_disk_needs_what_is_left_plus_one_gb(self):
        self.hub.files = {("o/r", "a.bin"): b"1"}
        self.hub.fake_size = {("o/r", "a.bin"): 2048 * MB}
        p = self.add_preset()
        self.free_disk(3072 * MB)
        self.assertTrue((await self.sd.view(p))["disk_ok"])
        self.free_disk(3072 * MB - 1)
        self.assertFalse((await self.sd.view(p))["disk_ok"])

    async def test_the_run_state_is_shown(self):
        p = self.add_preset()
        self.sd.RUN["t"] = {"state": "failed", "done": 7, "total": 9, "message": "boom"}
        v = await self.sd.view(p)
        self.assertEqual((v["state"], v["done"], v["total"], v["message"]), ("failed", 7, 9, "boom"))

    async def test_the_vram_in_the_badge_is_whole_gigabytes_rounded_down(self):
        p = self.sd.make_custom("o/r", "wan2.1_t2v_1.3B_Q4_K_M.gguf", "wan21-t2v-1.3b")
        self.sd.PRESETS.append(p)
        self.hub.files = {("o/r", "wan2.1_t2v_1.3B_Q4_K_M.gguf"): b"1"}
        self.hub.fake_size = {("o/r", "wan2.1_t2v_1.3B_Q4_K_M.gguf"): 900 * MB}
        for vram, gb in ((8191, 7), (8192, 8), (12288, 12)):
            with self.subTest(vram=vram):
                self.patch(self.sd, "_VRAM", vram)
                self.assertIn(f", {gb} GB VRAM,", (await self.sd.view(p))["name"])

    async def test_the_fit_badge_is_added_to_the_name(self):
        p = self.sd.make_custom("o/r", "wan2.1_t2v_1.3B_Q4_K_M.gguf", "wan21-t2v-1.3b")
        self.sd.PRESETS.append(p)
        self.hub.files = {("o/r", "wan2.1_t2v_1.3B_Q4_K_M.gguf"): b"1"}
        self.hub.fake_size = {("o/r", "wan2.1_t2v_1.3B_Q4_K_M.gguf"): 900 * MB}
        v = await self.sd.view(p)
        self.assertEqual(v["name"], p["name"] + " [fits, 8 GB VRAM, capped]")
        self.assertEqual((v["fit"]["need_mb"], v["fit"]["verdict"], v["fit"]["basis"]), (5120, "fits", "capped"))  # the flags cap the GPU at 5 GB

    async def test_active_needs_all_files_and_the_flags_in_place(self):
        p = self.add_preset()
        (self.root / "active-image.args").write_text(p["args"] + "\n")
        self.assertFalse((await self.sd.view(p))["active"])  # flags set but the file is missing
        (self.root / "a.bin").write_bytes(b"1")
        self.assertTrue((await self.sd.view(p))["active"])
        (self.root / "active-image.args").write_text("other\n")
        self.assertFalse((await self.sd.view(p))["active"])


class IsActiveTests(HubCase):
    def test_an_sd_preset_is_active_when_its_flags_are_set(self):
        p = self.add_preset()
        self.assertFalse(self.sd.is_active(p))
        (self.root / "active-image.args").write_text(p["args"] + "\n")
        self.assertTrue(self.sd.is_active(p))
        (self.root / "active-image.args").write_text("-m /models/other.bin\n")
        self.assertFalse(self.sd.is_active(p))

    def test_an_sd_video_preset_is_not_in_use_while_cogvideo_has_the_video_jobs(self):
        p = self.add_preset(kind="video")
        (self.root / "active-video.args").write_text(p["args"] + "\n")
        self.assertTrue(self.sd.is_active(p))
        self.sd.ENGINE_FILE.write_text("cogvideox-2b\n")
        self.assertFalse(self.sd.is_active(p))
        img = self.add_preset("i", kind="image", args="-m /models/i.bin")
        (self.root / "active-image.args").write_text(img["args"] + "\n")
        self.assertTrue(self.sd.is_active(img))  # the engine only takes the video jobs

    def test_an_engine_preset_is_active_when_it_is_the_engine(self):
        cog = self.sd.preset("cogvideox-2b")
        self.assertFalse(self.sd.is_active(cog))
        self.sd.ENGINE_FILE.write_text("cogvideox-2b\n")
        self.assertTrue(self.sd.is_active(cog))
        self.sd.ENGINE_FILE.write_text("other\n")
        self.assertFalse(self.sd.is_active(cog))


class ListTests(HubCase):
    async def test_the_list_holds_both_servers_every_model_and_the_free_disk(self):
        async def state(kind): return {"up": kind}

        async def view(p): return {"id": p["id"]}
        self.free_disk(5 * MB + 123)
        with mock.patch.object(self.sd, "server_state", state), mock.patch.object(self.sd, "view", view):
            out = await self.sd.api_list()
        self.assertEqual(out["servers"], {"image": {"up": "image"}, "video": {"up": "video"}})
        self.assertEqual([m["id"] for m in out["models"]], [p["id"] for p in self.sd.PRESETS])
        self.assertEqual(out["disk_free_mb"], 5)

    async def test_without_a_models_folder_the_free_disk_is_zero(self):
        async def state(kind): return {}

        async def view(p): return {}
        gone = self.root / "gone"
        self.patch(self.sd, "SD_DIR", gone)
        with mock.patch.object(self.sd, "server_state", state), mock.patch.object(self.sd, "view", view):
            self.assertEqual((await self.sd.api_list())["disk_free_mb"], 0)


class DownloadTests(HubCase):
    def setUp(self):
        super().setUp()
        self.data = b"model-bytes" * 300
        self.hub.files = {("o/r", "m.bin"): self.data}
        self.p = self.add_preset(files=[("o/r", "m.bin")])
        self.free_disk(10**12)

    async def test_a_download_runs_to_the_end(self):
        out = await self.sd.api_download(self.sd.IdBody(id="t"))
        self.assertEqual(out, {"id": "t"})
        run = self.sd.RUN["t"]
        self.assertEqual((run["state"], run["total"], run["message"]), ("downloading", len(self.data), ""))
        await run["task"]
        self.assertEqual((self.root / "m.bin").read_bytes(), self.data)
        self.assertNotIn("t", self.sd.RUN)

    async def test_unknown_model(self):
        await self.raises(404, self.sd.api_download(self.sd.IdBody(id="nope")), "unknown model")

    async def test_the_models_folder_is_created_when_it_is_missing(self):
        self.patch(self.sd, "SD_DIR", self.root / "deep" / "models")
        await self.sd.api_download(self.sd.IdBody(id="t"))
        await self.sd.RUN["t"]["task"]
        self.assertEqual((self.root / "deep" / "models" / "m.bin").read_bytes(), self.data)
        self.sd.RUN.clear()
        await self.raises(409, self.sd.api_download(self.sd.IdBody(id="t")), "already downloaded")  # the folder already exists now

    async def test_one_download_at_a_time(self):
        self.sd.RUN["other"] = {"state": "downloading"}
        await self.raises(409, self.sd.api_download(self.sd.IdBody(id="t")), "another download is running")
        self.assertNotIn("t", self.sd.RUN)
        self.sd.RUN["other"] = {"state": "failed"}  # a failed one does not block
        await self.sd.api_download(self.sd.IdBody(id="t"))
        await self.sd.RUN["t"]["task"]

    async def test_already_downloaded(self):
        (self.root / "m.bin").write_bytes(self.data)
        await self.raises(409, self.sd.api_download(self.sd.IdBody(id="t")), "already downloaded")
        self.assertNotIn("t", self.sd.RUN)

    async def test_hub_errors_free_the_slot(self):
        self.hub.down = True
        await self.raises(502, self.sd.api_download(self.sd.IdBody(id="t")), "unreachable")
        self.assertNotIn("t", self.sd.RUN)
        self.hub.down = False
        self.hub.status["info"] = 404
        await self.raises(404, self.sd.api_download(self.sd.IdBody(id="t")), "not found")
        self.assertNotIn("t", self.sd.RUN)

    async def test_the_disk_must_hold_the_rest_plus_one_gb_and_a_part_file_counts(self):
        async def nothing(p, infs, run): return None
        self.hub.fake_size = {("o/r", "m.bin"): 2000 * MB}
        with mock.patch.object(self.sd, "fetch_all", nothing):
            self.free_disk(3024 * MB - 1)
            await self.raises(409, self.sd.api_download(self.sd.IdBody(id="t")), "not enough free disk space")
            self.assertNotIn("t", self.sd.RUN)
            self.free_disk(3024 * MB)
            self.assertEqual(await self.sd.api_download(self.sd.IdBody(id="t")), {"id": "t"})
            await self.sd.RUN.pop("t")["task"]
            (self.root / "m.bin.part").write_bytes(b"x" * 500)
            self.free_disk(3024 * MB - 500 - 1)
            await self.raises(409, self.sd.api_download(self.sd.IdBody(id="t")), "not enough free disk space")
            self.free_disk(3024 * MB - 500)
            await self.sd.api_download(self.sd.IdBody(id="t"))
            await self.sd.RUN["t"]["task"]

    async def test_a_cancel_during_the_check_wins(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def slow(p):
            entered.set()
            await release.wait()
            return [{"size": 1, "sha256": None}]
        with mock.patch.object(self.sd, "infos", slow):
            first = asyncio.create_task(self.sd.api_download(self.sd.IdBody(id="t")))
            await entered.wait()
            self.assertEqual(await self.sd.api_cancel(self.sd.IdBody(id="t")), {"ok": True})
            release.set()
            with self.assertRaises(self.sd.HTTPException) as e:
                await first
        self.assertEqual((e.exception.status_code, e.exception.detail), (409, "download was cancelled"))
        self.assertNotIn("t", self.sd.RUN)

    async def test_a_failed_check_does_not_remove_a_newer_run(self):
        entered, release = asyncio.Event(), asyncio.Event()
        newer = {"state": "failed"}

        async def slow(p):
            entered.set()
            await release.wait()
            raise self.sd.HTTPException(502, "late")
        with mock.patch.object(self.sd, "infos", slow):
            first = asyncio.create_task(self.sd.api_download(self.sd.IdBody(id="t")))
            await entered.wait()
            self.sd.RUN["t"] = newer
            release.set()
            with self.assertRaises(self.sd.HTTPException):
                await first
        self.assertIs(self.sd.RUN["t"], newer)


class CancelTests(HubCase):
    async def test_unknown_model(self):
        await self.raises(404, self.sd.api_cancel(self.sd.IdBody(id="nope")), "unknown model")

    async def test_idle_and_failed_runs(self):
        self.add_preset()
        self.assertEqual(await self.sd.api_cancel(self.sd.IdBody(id="t")), {"ok": True})
        self.sd.RUN["t"] = {"state": "failed", "message": "boom"}
        self.assertEqual(await self.sd.api_cancel(self.sd.IdBody(id="t")), {"ok": True})
        self.assertNotIn("t", self.sd.RUN)

    async def test_a_running_download_is_cancelled(self):
        self.add_preset()
        task = asyncio.create_task(asyncio.sleep(30))
        self.sd.RUN["t"] = {"state": "downloading", "task": task}
        await self.sd.api_cancel(self.sd.IdBody(id="t"))
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertNotIn("t", self.sd.RUN)


class UseTests(HubCase):
    def have(self, p):
        for f in p["files"]:
            self.sd.dest(f).parent.mkdir(parents=True, exist_ok=True)
            self.sd.dest(f).write_text("x")

    async def test_checks_before_anything_is_written(self):
        await self.raises(404, self.sd.api_use(self.sd.IdBody(id="nope")), "unknown model")
        p = self.add_preset()
        await self.raises(409, self.sd.api_use(self.sd.IdBody(id="t")), "download the model first")
        self.assertEqual(list(self.root.iterdir()), [])
        for files in ([("o/r", "a b.bin")], [("o/r", "a.bin", "d/x*.bin")], [("o/r", "[a].bin")], [("o/r", "a?.bin")]):
            with self.subTest(files=files):
                p["files"] = files
                await self.raises(409, self.sd.api_use(self.sd.IdBody(id="t")), "space or a wildcard")

    async def test_the_flags_are_written_for_the_kind_and_not_rewritten_when_equal(self):
        p = self.add_preset(kind="video")
        self.have(p)
        self.assertEqual(await self.sd.api_use(self.sd.IdBody(id="t")), {"ok": True})
        f = self.root / "active-video.args"
        self.assertEqual(f.read_text(), p["args"] + "\n")
        os.utime(f, (1000, 1000))
        await self.sd.api_use(self.sd.IdBody(id="t"))
        self.assertEqual(f.stat().st_mtime, 1000)  # same flags again would only restart the server
        p["args"] = "-m /models/a.bin --steps 4"
        await self.sd.api_use(self.sd.IdBody(id="t"))
        self.assertEqual(f.read_text(), "-m /models/a.bin --steps 4\n")

    async def test_an_sd_video_model_takes_the_video_jobs_back_from_cogvideo(self):
        p = self.add_preset(kind="video")
        self.have(p)
        self.sd.ENGINE_FILE.write_text("cogvideox-2b\n")
        await self.sd.api_use(self.sd.IdBody(id="t"))
        self.assertFalse(self.sd.ENGINE_FILE.exists())
        (self.root / "active-image.args").write_text("keep\n")
        img = self.add_preset("i", kind="image", files=[("o/r", "i.bin")])
        self.have(img)
        self.sd.ENGINE_FILE.write_text("cogvideox-2b\n")
        await self.sd.api_use(self.sd.IdBody(id="i"))
        self.assertTrue(self.sd.ENGINE_FILE.exists())  # an image model leaves the video engine alone

    async def test_an_engine_preset_writes_its_id_and_no_flags(self):
        cog = self.sd.preset("cogvideox-2b")
        self.have(cog)
        self.assertEqual(await self.sd.api_use(self.sd.IdBody(id="cogvideox-2b")), {"ok": True})
        self.assertEqual(self.sd.ENGINE_FILE.read_text(), "cogvideox-2b\n")
        self.assertFalse((self.root / "active-video.args").exists())


class CheckAndAddTests(HubCase):
    def repo(self, files, sizes=None):
        self.hub.files = {("o/r", p): data for p, data in files.items()}
        self.hub.fake_size = {("o/r", p): n for p, n in (sizes or {}).items()}

    def checkpoint(self, kind="sd15"):
        raw = json.dumps(fake_header(kind)).encode()
        return struct.pack("<Q", len(raw)) + raw + b"\0" * 16

    async def test_a_repo_is_checked_family_by_family(self):
        self.repo({"wan2.1_t2v_1.3B_Q4_K_M.gguf": b"1", "z_image_turbo-Q4_0.gguf": b"1", "README.md": b"1"},
                  {"wan2.1_t2v_1.3B_Q4_K_M.gguf": 900 * MB, "z_image_turbo-Q4_0.gguf": 2500 * MB})
        out = await self.sd.api_check(self.sd.RepoBody(repo="https://huggingface.co/o/r/tree/main"))
        self.assertEqual(out["repo"], "o/r")
        self.assertEqual(out["skipped"], 0)
        self.assertEqual([f["family"] for f in out["families"]], ["z-image-turbo", "wan21-t2v-1.3b"])  # the order of TEMPLATES
        z, w = out["families"]
        self.assertEqual((z["kind"], z["name"]), ("image", self.sd.base("z-image-turbo")["name"]))
        self.assertEqual(w["kind"], "video")
        v = w["variants"][0]
        self.assertEqual((v["path"], v["size_mb"], v["fit"]["need_mb"], v["fit"]["verdict"]), ("wan2.1_t2v_1.3B_Q4_K_M.gguf", 900, 5120, "fits"))
        self.assertNotIn("detail", v)
        self.assertEqual(self.hub.requests[0].url.path, "/api/models/o/r/tree/main")

    async def test_checkpoints_are_found_by_their_header(self):
        self.repo({"my-sd15.safetensors": self.checkpoint("sd15"), "my-sdxl-turbo.safetensors": self.checkpoint("sdxl"), "notes.txt": b"1"},
                  {"my-sd15.safetensors": 2000 * MB, "my-sdxl-turbo.safetensors": 6000 * MB, "notes.txt": 1})
        out = await self.sd.api_check(self.sd.RepoBody(repo="o/r"))
        by = {f["family"]: f for f in out["families"]}
        self.assertEqual(sorted(by), ["sd15", "sdxl"])
        info = self.sd.checkpoint_info(fake_header("sd15"))
        v = by["sd15"]["variants"][0]
        self.assertEqual(v["detail"], f"{info['dtype']}, {info['params'] / 1e9:.1f}B parameters")
        self.assertNotIn("warning", v)
        self.assertEqual(v["fit"]["source"], "header")
        w = by["sdxl"]["variants"][0]
        self.assertIn("distilled", w["warning"])
        self.assertEqual(w["size_mb"], 6000)

    async def test_only_the_twelve_largest_candidates_are_read(self):
        sizes = {f"m{i:02}.safetensors": (2000 + i) * MB for i in range(14)}
        self.repo({p: b"" for p in sizes}, sizes)
        with self.assertRaises(self.sd.HTTPException) as e:
            await self.sd.api_check(self.sd.RepoBody(repo="o/r"))
        self.assertEqual(e.exception.status_code, 400)
        read = sorted(r.url.path.rsplit("/", 1)[-1] for r in self.hub.requests if "range" in r.headers)
        self.assertEqual(read, [f"m{i:02}.safetensors" for i in range(2, 14)])  # m00 and m01 are the smallest two
        self.repo({p: self.checkpoint() for p in sizes}, sizes)
        out = await self.sd.api_check(self.sd.RepoBody(repo="o/r"))
        self.assertEqual(out["skipped"], 2)
        self.assertEqual(len(out["families"][0]["variants"]), 12)

    async def test_an_unsupported_repo_names_what_is_supported(self):
        self.repo({"README.md": b"1"})
        e = await self.raises(400, self.sd.api_check(self.sd.RepoBody(repo="o/r")), "unsupported model family; supported: ")
        self.assertIn("Z-Image Turbo", e.detail)
        self.assertNotIn("CogVideoX", e.detail)
        self.assertNotIn("(", e.detail)

    async def test_bad_repo_names_and_hub_errors(self):
        await self.raises(400, self.sd.api_check(self.sd.RepoBody(repo="not a repo")), "owner/repo")
        await self.raises(400, self.sd.api_add(self.sd.AddBody(repo="x", path="a.gguf")), "owner/repo")
        self.hub.status["tree"] = 404
        await self.raises(404, self.sd.api_check(self.sd.RepoBody(repo="o/r")), "not found")
        self.hub.status["tree"] = 403
        await self.raises(403, self.sd.api_add(self.sd.AddBody(repo="o/r", path="a.gguf")), "gated")

    async def test_adding_a_file_by_its_name(self):
        self.repo({"wan2.1_t2v_1.3B_Q4_K_M.gguf": b"1"}, {"wan2.1_t2v_1.3B_Q4_K_M.gguf": 900 * MB})
        for f in self.sd.base("wan21-t2v-1.3b")["files"][1:]:  # the text encoder and the VAE the custom model shares
            self.hub.files[(f[0], f[1])] = b"1"
            self.hub.fake_size[(f[0], f[1])] = 50 * MB
        v = await self.sd.api_add(self.sd.AddBody(repo="https://huggingface.co/o/r", path="/wan2.1_t2v_1.3B_Q4_K_M.gguf/"))
        saved = json.loads((self.root / "custom.json").read_text())
        self.assertEqual([p["id"] for p in saved], [v["id"]])
        self.assertEqual((saved[0]["family"], saved[0]["files"][0][:2], saved[0]["custom"]), ("wan21-t2v-1.3b", ["o/r", "wan2.1_t2v_1.3B_Q4_K_M.gguf"], True))
        self.assertNotIn("info", saved[0])  # recognised by its name: no header was read
        self.assertFalse(any("range" in r.headers for r in self.hub.requests))
        self.assertEqual((v["ready"], v["size_mb"], v["files"][0]["name"].startswith("custom/"), v["kind"]), (False, 1000, True, "video"))
        await self.raises(409, self.sd.api_add(self.sd.AddBody(repo="o/r", path="wan2.1_t2v_1.3B_Q4_K_M.gguf")), "already added")
        self.assertEqual(len(json.loads((self.root / "custom.json").read_text())), 1)

    async def test_adding_a_checkpoint_records_what_its_header_says(self):
        self.repo({"my.safetensors": self.checkpoint("sdxl")}, {"my.safetensors": 6000 * MB})
        v = await self.sd.api_add(self.sd.AddBody(repo="o/r", path="my.safetensors"))
        saved = json.loads((self.root / "custom.json").read_text())[0]
        self.assertEqual(saved["family"], "sdxl")
        self.assertEqual(saved["info"]["mb"], self.sd.checkpoint_info(fake_header("sdxl"))["mb"])
        self.assertEqual(v["fit"]["source"], "header")

    async def test_files_that_cannot_be_added(self):
        self.repo({"README.md": b"1", "tiny.safetensors": self.checkpoint(), "big-junk.safetensors": b"junk", "wan2.1_t2v_1.3B_Q4.gguf": b"1"},
                  {"tiny.safetensors": 10 * MB, "big-junk.safetensors": 3000 * MB})
        await self.raises(404, self.sd.api_add(self.sd.AddBody(repo="o/r", path="nope.gguf")), "nope.gguf not found in o/r")
        for path in ("README.md", "tiny.safetensors", "big-junk.safetensors"):  # not a model / too small to be a checkpoint / header unreadable
            with self.subTest(path=path):
                await self.raises(400, self.sd.api_add(self.sd.AddBody(repo="o/r", path=path)), "unsupported model family for that file")
        for path in ("", "../x.gguf", "a b.gguf", "a*.gguf", "a\\b.gguf"):
            with self.subTest(path=path):
                await self.raises(400, self.sd.api_add(self.sd.AddBody(repo="o/r", path=path)))
        self.assertFalse((self.root / "custom.json").exists())


class DeleteTests(HubCase):
    def touch(self, *names):
        for n in names:
            p = self.root / n
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")

    async def test_unknown_and_running(self):
        await self.raises(404, self.sd.api_delete("nope"), "unknown model")
        self.add_preset()
        self.touch("a.bin")
        self.sd.RUN["t"] = {"state": "downloading"}
        await self.raises(409, self.sd.api_delete("t"), "cancel the download first")
        self.assertTrue((self.root / "a.bin").exists())
        self.sd.RUN["t"] = {"state": "failed"}
        await self.sd.api_delete("t")
        self.assertNotIn("t", self.sd.RUN)

    async def test_files_part_files_and_emptied_folders_go_but_not_the_models_folder(self):
        self.add_preset(files=[("o/r", "x", "m/sub/a.bin"), ("o/r", "y", "m/b.bin"), ("o/r", "z", "c.bin")])
        self.touch("m/sub/a.bin", "m/b.bin.part", "c.bin", "m/keep.txt")
        self.assertEqual(await self.sd.api_delete("t"), {"ok": True})
        left = sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*"))
        self.assertEqual(left, ["m", "m/keep.txt"])  # m/sub is gone, m still holds keep.txt, the root stays

    async def test_a_shared_file_stays_while_another_model_still_has_files(self):
        self.add_preset("p1", files=[("o/r", "a.bin"), ("o/r", "shared.bin")])
        self.add_preset("p2", files=[("o/r", "b.bin"), ("o/r", "shared.bin")])
        self.touch("a.bin", "b.bin", "shared.bin")
        await self.sd.api_delete("p1")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["b.bin", "shared.bin"])
        await self.sd.api_delete("p2")  # now p1 has nothing on disk: the shared file goes with the last one
        self.assertEqual(list(self.root.iterdir()), [])

    async def test_the_server_flags_go_back_to_env_only_when_they_were_this_models(self):
        self.add_preset()
        self.touch("a.bin")
        (self.root / "active-image.args").write_text("-m /models/other.bin\n")
        await self.sd.api_delete("t")
        self.assertTrue((self.root / "active-image.args").exists())
        self.add_preset("t2", files=[("o/r", "b.bin")], args="-m /models/b.bin")
        self.touch("b.bin")
        (self.root / "active-image.args").write_text("-m /models/b.bin\n")
        await self.sd.api_delete("t2")
        self.assertFalse((self.root / "active-image.args").exists())

    async def test_cogvideo_gives_the_video_jobs_back_only_when_it_was_the_engine(self):
        cog = self.sd.preset("cogvideox-2b")
        for f in cog["files"]:
            self.touch(str(self.sd.dest(f).relative_to(self.root)))
        self.sd.ENGINE_FILE.write_text("something-else\n")
        await self.sd.api_delete("cogvideox-2b")
        self.assertTrue(self.sd.ENGINE_FILE.exists())
        for f in cog["files"]:
            self.touch(str(self.sd.dest(f).relative_to(self.root)))
        self.sd.ENGINE_FILE.write_text("cogvideox-2b\n")
        await self.sd.api_delete("cogvideox-2b")
        self.assertFalse(self.sd.ENGINE_FILE.exists())
        self.assertTrue(any(p["id"] == "cogvideox-2b" for p in self.sd.PRESETS))  # a built-in preset stays in the list

    async def test_a_custom_model_leaves_the_list_and_the_saved_file(self):
        self.hub.files = {("o/r", "wan2.1_t2v_1.3B_Q4_K_M.gguf"): b"1"}
        v = await self.sd.api_add(self.sd.AddBody(repo="o/r", path="wan2.1_t2v_1.3B_Q4_K_M.gguf"))
        self.assertEqual(len(json.loads((self.root / "custom.json").read_text())), 1)
        await self.sd.api_delete(v["id"])
        self.assertFalse(any(p["id"] == v["id"] for p in self.sd.PRESETS))
        self.assertEqual(json.loads((self.root / "custom.json").read_text()), [])


class CogI2VPresetTests(HubCase):
    """CogVideoX-5b-I2V: a second preset of the cogvideo engine that starts every video from a picture."""

    def have(self, p):
        for f in p["files"]:
            self.sd.dest(f).parent.mkdir(parents=True, exist_ok=True)
            self.sd.dest(f).write_text("x")

    def test_the_files_are_one_diffusers_folder_of_their_own(self):
        p = self.sd.preset("cogvideox-5b-i2v")
        self.assertEqual((p["engine"], p["kind"], p["i2v"], p["needs_picture"]), ("cogvideo", "video", True, True))
        self.assertTrue(all(f[0] == "zai-org/CogVideoX-5b-I2V" and f[2] == "CogVideoX-5b-I2V/" + f[1] for f in p["files"]))
        names = {f[1] for f in p["files"]}
        self.assertLessEqual({"model_index.json", "transformer/diffusion_pytorch_model.safetensors.index.json", "vae/diffusion_pytorch_model.safetensors",
                              *(f"transformer/diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3))}, names)
        two = self.sd.preset("cogvideox-2b")
        self.assertFalse({self.sd.dest(f) for f in p["files"]} & {self.sd.dest(f) for f in two["files"]})  # no shared file: each can be deleted alone
        self.assertFalse(two.get("i2v") or two.get("needs_picture"))

    def test_it_is_the_engine_only_with_all_of_its_files(self):
        p = self.sd.preset("cogvideox-5b-i2v")
        self.sd.ENGINE_FILE.write_text("cogvideox-5b-i2v\n")
        self.assertIsNone(self.sd.cog_preset())
        self.assertEqual((self.sd.cog_active(), self.sd.video_needs_picture()), (False, False))
        self.have(p)
        self.assertEqual(self.sd.cog_preset()["id"], "cogvideox-5b-i2v")
        self.assertEqual((self.sd.cog_active(), self.sd.video_start_support(), self.sd.video_needs_picture()), (True, True, True))

    def test_the_text_to_video_model_cannot_start_from_a_picture_and_needs_none(self):
        self.have(self.sd.preset("cogvideox-2b"))
        self.sd.ENGINE_FILE.write_text("cogvideox-2b\n")
        self.assertEqual((self.sd.cog_active(), self.sd.video_start_support(), self.sd.video_needs_picture()), (True, False, False))

    def test_the_fit_counts_the_three_transformer_shards_and_the_vae_but_not_the_text_encoder(self):
        p = self.sd.preset("cogvideox-5b-i2v")
        sizes = [{"transformer/diffusion_pytorch_model-00001-of-00003.safetensors": 4990, "transformer/diffusion_pytorch_model-00002-of-00003.safetensors": 4990,
                  "transformer/diffusion_pytorch_model-00003-of-00003.safetensors": 1270, "vae/diffusion_pytorch_model.safetensors": 862,
                  "text_encoder/model-00001-of-00002.safetensors": 4990}.get(f[1], 1) * self.sd.MB for f in p["files"]]
        self.assertAlmostEqual(self.sd.weights_mb(p, sizes, self.sd.TEMPLATES["cogvideox-5b-i2v"]), 4990 + 4990 + 1270 + 862, delta=1)


if __name__ == "__main__":
    unittest.main()
