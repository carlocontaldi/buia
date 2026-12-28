"""models.py against fake HTTP servers (httpx.MockTransport): the llama-server router client and its event stream, the Hugging Face file
listing and GGUF header reads, the repo check and every /api model endpoint. No network, no GPU.
Run: python -m unittest discover -s tests"""
import asyncio
import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_model_fit import gguf, kv, text, u32
from test_model_quants import HAVE, load_models

try:
    import httpx
except ImportError:  # the tests below are skipped without it
    httpx = None

MB = 1024 * 1024
GB = 1000 ** 3


def tiny_gguf(pad=0, count=None):
    """A GGUF header for a small llama; pad adds a long string value in front of the architecture numbers."""
    entries = [text("general.architecture", "llama"), text("general.name", "Tiny")]
    if pad:
        entries.append(kv("x.pad", 8, struct.pack("<Q", pad) + b"p" * pad))
    entries += [u32("llama.block_count", 32), u32("llama.embedding_length", 4096), u32("llama.attention.head_count", 32),
                u32("llama.attention.head_count_kv", 8), u32("llama.context_length", 8192)]
    return gguf(*entries, count=count)


def shard(*tensors):
    """A GGUF shard header: one key, then the names of its tensors."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + text("split.name", "x")
    return head + b"".join(struct.pack("<Q", len(t)) + t.encode() + struct.pack("<IQIQ", 1, 8, 0, 0) for t in tensors)


class Fake:
    """llama-server's router (host llama) and Hugging Face (host huggingface.co) behind one transport."""

    def __init__(self):
        self.requests = []
        self.router = {"GET /models": (200, {"data": []})}   # "METHOD /path" -> (status, json or text) ; a list is played one entry per call
        self.hf_status = None
        self.tree_pages = None        # list of (items, next url or None); None = one page from `files`
        self.files = []               # [(path, size)] listed as files
        self.blobs = {}               # path -> bytes served for resolve/main/<path> with Range
        self.resolve_status = None
        self.sse = []                 # lines of the router's event stream
        self.sse_status = 200
        self.redirect = False         # answer the first request for a Hugging Face URL with a 307 to the same URL plus ?r=1
        self.down = set()             # hosts that refuse connections
        self.chunks = None            # served bytes per chunk, counted in .sent (stream test)
        self.sent = 0
        self.real = httpx.AsyncClient

    def handler(self, request):
        self.requests.append(request)
        host, path = request.url.host, request.url.path
        if host in self.down:
            raise httpx.ConnectError("down", request=request)
        if host == "llama":
            if path == "/models/sse":
                return httpx.Response(self.sse_status, content="\n".join(self.sse).encode())
            entry = self.router.get(f"{request.method} {path}", (200, {}))
            if isinstance(entry, list):
                entry = entry.pop(0) if len(entry) > 1 else entry[0]
            code, body = entry
            return httpx.Response(code, json=body) if not isinstance(body, str) else httpx.Response(code, content=body.encode())
        if self.redirect and request.url.params.get("r") != "1":
            return httpx.Response(307, headers={"location": str(request.url.copy_add_param("r", "1"))})
        if self.hf_status and "/tree/main" in path:
            return httpx.Response(self.hf_status)
        if path.endswith("/tree/main"):
            if self.tree_pages is not None:
                page = int(request.url.params.get("page", "0"))
                items, nxt = self.tree_pages[page]
                target = f"https://huggingface.co{path}?page={page + 1}"
                headers = {"link": "; ".join(["<" + target + ">", 'rel="next"'])} if nxt else {}
                return httpx.Response(200, json=items, headers=headers)
            return httpx.Response(200, json=[{"type": "directory", "path": "sub"}] + [
                {"type": "file", "path": p, "size": 1, "lfs": {"size": n}} for p, n in self.files])
        if "/resolve/main/" in path:
            if self.resolve_status:
                return httpx.Response(self.resolve_status)
            blob = self.blobs[path.split("/resolve/main/", 1)[1]]
            lo, hi = request.headers["range"].split("=")[1].split("-")
            data = blob[int(lo):int(hi) + 1]
            if self.chunks:
                async def gen():
                    for i in range(0, len(blob), self.chunks):
                        self.sent += 1
                        yield blob[i:i + self.chunks]
                return httpx.Response(200, content=gen())
            return httpx.Response(206, content=data)
        return httpx.Response(404)

    def patched(self):
        return mock.patch.object(httpx, "AsyncClient", lambda **kw: self.real(transport=httpx.MockTransport(self.handler), **kw))

    def calls(self, host="llama"):
        return [f"{r.method} {r.url.path}" for r in self.requests if r.url.host == host]


@unittest.skipUnless(HAVE, "needs fastapi and httpx")
class ModelsCase(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_models()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = Path(self.tmp.name) / "settings.json"
        self.patch(self.m, "SETTINGS", self.settings)
        self.patch(self.m, "HF_TOKEN", "")
        self.m.LIVE.clear()
        self.m._CACHE.clear()
        self.addCleanup(self.m.LIVE.clear)
        self.addCleanup(self.m._CACHE.clear)
        self.fake = Fake()
        cm = self.fake.patched()
        cm.start()
        self.addCleanup(cm.stop)

    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 10  # the 70 MB header test is slow on purpose; no debug-mode warning for it

    def patch(self, *a, **kw):
        p = mock.patch.object(*a, **kw)
        v = p.start()
        self.addCleanup(p.stop)
        return v

    def models_json(self, *items):
        self.fake.router["GET /models"] = (200, {"data": [{"id": i, "status": {"value": s}} for i, s in items]})

    async def http_error(self, code, coro, text=""):
        with self.assertRaises(self.m.HTTPException) as e:
            await coro
        self.assertEqual(e.exception.status_code, code)
        self.assertIn(text, str(e.exception.detail))
        return e.exception


class RouterClientTests(ModelsCase):
    FUNCS = (("router_models", "/models"), ("router_models_load", "/models/load"), ("router_models_unload", "/models/unload"))

    async def test_each_call_goes_to_its_fixed_path_on_the_llama_service(self):
        for name, path in self.FUNCS:
            with self.subTest(name=name):
                self.fake.requests.clear()
                self.fake.router[f"POST {path}"] = (200, {"ok": name})
                self.assertEqual(await getattr(self.m, name)("POST", json={"model": "x"}), {"ok": name})
                req = self.fake.requests[0]
                self.assertEqual((req.method, req.url.host, req.url.port, req.url.path), ("POST", "llama", 8080, path))
                self.assertEqual(json.loads(req.content), {"model": "x"})

    async def test_query_parameters_are_passed_on(self):
        await self.m.router_models("GET", params={"reload": "1"})
        self.assertEqual(self.fake.requests[0].url.params["reload"], "1")

    async def test_errors_become_http_errors_with_the_start_of_the_body(self):
        for name, path in self.FUNCS:
            with self.subTest(name=name):
                self.fake.router[f"POST {path}"] = (409, "x" * 500)
                e = await self.http_error(409, getattr(self.m, name)("POST"))
                self.assertEqual(e.detail, "x" * 300)
                self.fake.router[f"POST {path}"] = (399, {"fine": True})
                self.assertEqual(await getattr(self.m, name)("POST"), {"fine": True})  # below 400 is not an error
                self.fake.router[f"POST {path}"] = (400, "bad")
                await self.http_error(400, getattr(self.m, name)("POST"), "bad")

    async def test_an_unreachable_router_is_a_502(self):
        self.fake.down.add("llama")
        for name, _ in self.FUNCS:
            with self.subTest(name=name):
                await self.http_error(502, getattr(self.m, name)("POST"), "llama-server unreachable")

    async def test_a_body_that_is_not_json_counts_as_empty(self):
        for name, path in self.FUNCS:
            with self.subTest(name=name):
                self.fake.router[f"POST {path}"] = (200, "plain text")
                self.assertEqual(await getattr(self.m, name)("POST"), {})


class ListModelsTests(ModelsCase):
    async def test_status_failed_flag_and_defaults(self):
        self.fake.router["GET /models"] = (200, {"data": [
            {"id": "a", "status": {"value": "loaded"}}, {"id": "b"}, {"id": "c", "status": {"value": "unloaded", "failed": True}}]})
        self.assertEqual(await self.m.list_models(), [{"id": "a", "status": "loaded", "failed": False},
                                                     {"id": "b", "status": "unloaded", "failed": False},
                                                     {"id": "c", "status": "unloaded", "failed": True}])

    async def test_reload_is_asked_only_when_wanted(self):
        await self.m.list_models()
        await self.m.list_models(True)
        self.assertEqual([dict(r.url.params) for r in self.fake.requests], [{}, {"reload": "1"}])

    async def test_the_progress_of_a_download_is_added_up(self):
        self.fake.router["GET /models"] = (200, {"data": [
            {"id": "d", "status": {"value": "downloading", "progress": {"f1": {"done": 5, "total": 10}, "f2": {"done": 1}, "f3": {"total": 2}, "f4": "skip me"}}},
            {"id": "e", "status": {"value": "loaded", "progress": {"f1": {"done": 5, "total": 10}}}},
            {"id": "f", "status": {"value": "downloading"}}]})
        got = {m["id"]: m for m in await self.m.list_models()}
        self.assertEqual((got["d"]["done"], got["d"]["total"]), (6, 12))
        self.assertNotIn("done", got["e"])  # progress only counts while downloading
        self.assertNotIn("done", got["f"])

    async def test_a_loading_model_shows_the_live_progress(self):
        self.models_json(("a", "loading"), ("b", "loaded"))
        self.m.LIVE["a"] = {"state": "loading", "progress": 0.5}
        self.m.LIVE["b"] = {"state": "loading", "progress": 0.9}
        got = {m["id"]: m for m in await self.m.list_models()}
        self.assertEqual(got["a"]["progress"], 0.5)
        self.assertEqual(got["b"]["progress"], 0.9)  # whatever the router says, a live loading state is shown
        self.m.LIVE["a"] = {"state": "downloading", "done": 1, "total": 2}
        self.assertNotIn("progress", {m["id"]: m for m in await self.m.list_models()}["a"])

    async def test_downloads_the_router_does_not_list_yet_are_added(self):
        self.models_json(("known", "unloaded"))
        self.m.LIVE.update({"known": {"state": "downloading", "done": 1, "total": 2},
                            "new": {"state": "downloading", "done": 3, "total": 9},
                            "bad": {"state": "failed", "message": "boom"},
                            "loading-only": {"state": "loading", "progress": 0.1}})
        got = await self.m.list_models()
        self.assertEqual([m["id"] for m in got], ["known", "new", "bad"])
        self.assertEqual(got[1], {"id": "new", "status": "downloading", "failed": False, "message": None, "done": 3, "total": 9})
        self.assertEqual(got[2], {"id": "bad", "status": "failed", "failed": True, "message": "boom", "done": None, "total": None})


class SelectedModelTests(ModelsCase):
    def write(self, **kw):
        self.settings.write_text(json.dumps(kw))

    def test_settings_survive_a_round_trip_and_a_broken_file_is_empty(self):
        self.assertEqual(self.m.load_settings(), {})
        self.m.save_settings({"model": "a", "x": 1})
        self.assertEqual(self.m.load_settings(), {"model": "a", "x": 1})
        self.assertEqual(self.m.selected_model(), "a")
        self.settings.write_text("{broken")
        self.assertEqual(self.m.load_settings(), {})
        self.assertIsNone(self.m.selected_model())
        self.assertEqual([p.name for p in self.settings.parent.iterdir()], ["settings.json"])  # no temp file left behind

    def test_the_settings_folder_is_created_when_it_is_missing(self):
        self.patch(self.m, "SETTINGS", Path(self.tmp.name) / "deep" / "er" / "settings.json")
        self.m.save_settings({"model": "a"})
        self.assertEqual(self.m.selected_model(), "a")

    async def test_a_selected_model_is_used_without_asking_the_router(self):
        self.write(model="chosen")
        self.assertEqual(await self.m.resolve_model(), "chosen")
        self.assertEqual(self.fake.requests, [])

    async def test_the_only_installed_model_is_selected_and_remembered(self):
        self.write(other="keep")
        self.models_json(("only", "unloaded"))
        self.assertEqual(await self.m.resolve_model(), "only")
        self.assertEqual(self.m.load_settings(), {"other": "keep", "model": "only"})

    async def test_only_usable_models_count(self):
        for status in ("loaded", "loading", "unloaded", "sleeping"):
            with self.subTest(status=status):
                self.models_json(("only", status), ("busy", "downloading"))
                self.assertEqual(await self.m.resolve_model(), "only")
                self.settings.unlink()
        self.fake.router["GET /models"] = (200, {"data": [{"id": "x", "status": {"value": "loaded", "failed": True}}]})
        with self.assertRaisesRegex(RuntimeError, "No model selected. Open Settings, download one and select it."):
            await self.m.resolve_model()

    async def test_none_or_several_is_an_error(self):
        for items in ((), (("a", "loaded"), ("b", "unloaded"))):
            with self.subTest(n=len(items)):
                self.models_json(*items)
                with self.assertRaisesRegex(RuntimeError, "No model selected"):
                    await self.m.resolve_model()
        self.assertFalse(self.settings.exists())


class UnloadAllTests(ModelsCase):
    async def test_loaded_and_loading_models_are_unloaded_until_none_is_left(self):
        self.fake.router["GET /models"] = [
            (200, {"data": [{"id": "A", "status": {"value": "loaded"}}, {"id": "B", "status": {"value": "loading"}}, {"id": "C", "status": {"value": "unloaded"}}]}),
            (200, {"data": [{"id": "A", "status": {"value": "loaded"}}]}),
            (200, {"data": [{"id": "A", "status": {"value": "unloaded"}}]})]
        slept = []

        async def nap(s):
            slept.append(s)
        with mock.patch.object(self.m.asyncio, "sleep", nap):
            self.assertEqual(await self.m.unload_all(), ["A", "B"])
        posts = [json.loads(r.content) for r in self.fake.requests if r.method == "POST"]
        self.assertEqual(posts, [{"model": "A"}, {"model": "B"}])
        self.assertEqual(slept, [0.5])

    async def test_nothing_loaded_means_nothing_to_do(self):
        self.models_json(("A", "unloaded"), ("B", "sleeping"))
        self.assertEqual(await self.m.unload_all(), [])
        self.assertEqual(self.fake.calls(), ["GET /models", "GET /models"])

    async def test_it_gives_up_when_the_model_stays(self):
        self.models_json(("A", "loaded"))

        async def nap(s):
            return None
        with mock.patch.object(self.m.asyncio, "sleep", nap):
            with self.assertRaisesRegex(RuntimeError, "timed out waiting for the model to unload"):
                await self.m.unload_all(timeout=-1)


class WatchRouterTests(ModelsCase):
    """The event stream: LIVE follows it, odd events are ignored (and reported once), and it reconnects after any HTTP trouble."""

    async def run_watch(self, rounds=1):
        sleeps = []
        real_sleep = asyncio.sleep

        async def nap(s):
            sleeps.append(s)
            if len(sleeps) >= rounds:
                raise asyncio.CancelledError
            await real_sleep(0)
        out = io.StringIO()
        with mock.patch.object(self.m.asyncio, "sleep", nap), contextlib.redirect_stdout(out):
            with self.assertRaises(asyncio.CancelledError):
                await self.m.watch_router()
        return sleeps, out.getvalue()

    async def test_events_update_the_live_state_and_garbage_is_skipped(self):
        self.fake.sse = [": keep-alive", "", "data: not json", 'data: {"event": "download_progress", "model": "m", "data": {"f": {"done": 4, "total": 8}}}',
                         'data:{"event": "model_status", "model": "x", "data": {"status": "loading", "progress": {"value": 0.25}}}']
        sleeps, out = await self.run_watch()
        self.assertEqual(self.m.LIVE, {"m": {"state": "downloading", "done": 4, "total": 8}, "x": {"state": "loading", "progress": 0.25}})
        self.assertEqual((sleeps, out), ([3], ""))
        req = self.fake.requests[0]
        self.assertEqual((req.method, req.url.path), ("GET", "/models/sse"))

    async def test_an_event_it_cannot_read_is_reported_once_and_the_stream_goes_on(self):
        bad = 'data: {"event": "download_progress", "model": "m", "data": {"f": {"done": "x"}, "g": {"done": 1}}}'
        self.fake.sse = [bad, bad, 'data: {"event": "download_progress", "model": "ok", "data": {"f": {"done": 1, "total": 2}}}']
        _, out = await self.run_watch()
        self.assertEqual(out.count("watch_router: ignoring download_progress events it cannot read (TypeError:"), 1)
        self.assertIn("ok", self.m.LIVE)

    async def test_a_reconnect_message_is_printed_once_per_kind_of_trouble(self):
        self.fake.down.add("llama")
        sleeps, out = await self.run_watch(rounds=3)
        self.assertEqual(sleeps, [3, 3, 3])
        self.assertEqual(out, "watch_router: ConnectError: down; reconnecting in 3s\n")

    async def test_a_bad_status_ends_the_stream_attempt_and_it_reconnects(self):
        self.fake.sse_status = 500
        sleeps, out = await self.run_watch()
        self.assertEqual(sleeps, [3])
        self.assertTrue(out.startswith("watch_router: HTTPStatusError: "))


class LifespanTests(ModelsCase):
    async def test_the_watcher_runs_during_the_lifespan_and_is_cancelled_after(self):
        started = []
        holder = {}

        async def watcher():
            started.append(True)
            try:
                await asyncio.sleep(30)
            finally:
                holder["done"] = True
        with mock.patch.object(self.m, "watch_router", watcher):
            async with self.m.lifespan(None):
                await asyncio.sleep(0.01)
                self.assertEqual(started, [True])
                self.assertNotIn("done", holder)
            await asyncio.sleep(0.01)
        self.assertTrue(holder["done"])


class HfFilesTests(ModelsCase):
    async def test_only_gguf_files_are_listed_with_the_lfs_size(self):
        self.fake.files = [("a/Q4_K_M.GGUF", 7), ("README.md", 3), ("b.gguf", 5)]
        self.fake.tree_pages = [([{"type": "file", "path": "x.gguf", "size": 9}, {"type": "file", "path": "y.gguf"},
                                  {"type": "file", "path": "z.gguf", "size": 4, "lfs": {"size": 40}}, {"type": "directory", "path": "d.gguf"},
                                  {"type": "file", "path": "n.txt", "size": 1}], False)]
        self.assertEqual(await self.m.hf_files("o/r"), [{"path": "x.gguf", "size": 9}, {"path": "y.gguf", "size": 0}, {"path": "z.gguf", "size": 40}])
        req = self.fake.requests[0]
        self.assertEqual((req.url.path, req.url.params["recursive"]), ("/api/models/o/r/tree/main", "true"))

    async def test_the_extension_check_ignores_case(self):
        self.fake.tree_pages = [([{"type": "file", "path": "A.GGUF", "size": 1}], False)]
        self.assertEqual([f["path"] for f in await self.m.hf_files("o/r")], ["A.GGUF"])

    async def test_pages_are_followed_through_the_link_header(self):
        self.fake.tree_pages = [([{"type": "file", "path": "a.gguf", "size": 1}], True), ([{"type": "file", "path": "b.gguf", "size": 2}], True),
                                ([{"type": "file", "path": "c.gguf", "size": 3}], False)]
        self.assertEqual([f["path"] for f in await self.m.hf_files("o/r")], ["a.gguf", "b.gguf", "c.gguf"])
        later = [r.url for r in self.fake.requests[1:]]
        self.assertTrue(all("recursive" not in u.params for u in later))  # the next link already carries its own query

    async def test_listing_stops_at_5000_files(self):
        page = [{"type": "file", "path": f"{i}.gguf", "size": 1} for i in range(2500)]
        self.fake.tree_pages = [(page, True), (page, True), (page, True)]
        self.assertEqual(len(await self.m.hf_files("o/r")), 5000)
        self.assertEqual(len(self.fake.requests), 2)

    async def test_listing_stops_only_once_5000_files_are_there(self):
        def page(n, start): return [{"type": "file", "path": f"{start + i}.gguf", "size": 1} for i in range(n)]
        self.fake.tree_pages = [(page(2500, 0), True), (page(2499, 2500), True), (page(1, 4999), True), (page(1, 5000), False)]
        self.assertEqual(len(await self.m.hf_files("o/r")), 5000)  # 4999 files are not enough to stop: one more page is read
        self.assertEqual(len(self.fake.requests), 3)

    async def test_redirects_are_followed(self):
        self.fake.redirect = True
        self.fake.tree_pages = [([{"type": "file", "path": "a.gguf", "size": 1}], False)]
        self.assertEqual([f["path"] for f in await self.m.hf_files("o/r")], ["a.gguf"])

    def test_quant_tags_come_from_the_file_name_not_from_its_folder(self):
        got = self.m.group_quants([{"path": "BF16/m-Q4_K_M-00001-of-00002.gguf", "size": 10}, {"path": "BF16/m-Q4_K_M-00002-of-00002.gguf", "size": 7}])
        self.assertEqual(got, [{"tag": "Q4_K_M", "files": ["BF16/m-Q4_K_M-00001-of-00002.gguf", "BF16/m-Q4_K_M-00002-of-00002.gguf"], "size": 17}])

    async def test_status_codes_and_network_errors(self):
        for code, want, why in ((401, 403, "HF_TOKEN"), (403, 403, "gated or private"), (404, 404, "repo not found"), (500, 502, "Hugging Face unreachable")):
            with self.subTest(code=code):
                self.fake.hf_status = code
                await self.http_error(want, self.m.hf_files("o/r"), why)
        self.fake.hf_status = None
        self.fake.down.add("huggingface.co")
        await self.http_error(502, self.m.hf_files("o/r"), "Hugging Face unreachable")

    async def test_the_token_is_sent_only_when_there_is_one(self):
        self.fake.tree_pages = [([], False)]
        await self.m.hf_files("o/r")
        self.assertNotIn("authorization", self.fake.requests[0].headers)
        self.patch(self.m, "HF_TOKEN", "t0k")
        await self.m.hf_files("o/r")
        self.assertEqual(self.fake.requests[1].headers["authorization"], "Bearer t0k")
        self.assertEqual(self.m._hf_headers(), {"Authorization": "Bearer t0k"})

    def test_repo_names(self):
        v = self.m.valid_repo
        self.assertEqual(v(" https://huggingface.co/o/r/ "), "o/r")
        self.assertEqual(v("Own_er-1/re.po-2"), "Own_er-1/re.po-2")
        for bad in ("o", "o/r/x", "", "/", "-o/r", "o/-r", "o/r b", "../x", "o/..", "ö/r", "o/r?x", "https://example.com/o/r"):
            with self.subTest(bad=bad), self.assertRaises(self.m.HTTPException) as e:
                v(bad)
            self.assertEqual((e.exception.status_code, e.exception.detail), (400, "use the form owner/repo"))


class GgufHeaderReadTests(ModelsCase):
    def serve(self, blob):
        self.fake.blobs = {"m.gguf": blob}

    def ranges(self):
        return [r.headers["range"] for r in self.fake.requests]

    async def test_a_small_header_needs_one_range_request(self):
        self.serve(tiny_gguf())
        info = await self.m.gguf_header("o/r", "m.gguf")
        self.assertEqual((info["arch"], info["name"], info["layers"], info["ctx_train"]), ("llama", "Tiny", 32, 8192))
        self.assertEqual(self.ranges(), [f"bytes=0-{MB - 1}"])
        self.assertEqual(self.fake.requests[0].url.path, "/o/r/resolve/main/m.gguf")

    async def test_the_path_is_percent_encoded_and_the_token_sent(self):
        self.patch(self.m, "HF_TOKEN", "t0k")
        self.fake.blobs = {"a b/ü.gguf": tiny_gguf()}
        await self.m.gguf_header("o/r", "a b/ü.gguf")
        self.assertEqual(self.fake.requests[0].url.raw_path, b"/o/r/resolve/main/a%20b/%C3%BC.gguf")
        self.assertEqual(self.fake.requests[0].headers["authorization"], "Bearer t0k")

    async def test_a_longer_header_is_read_with_bigger_requests(self):
        for pad, want in ((MB, [1, 4]), (5 * MB, [1, 4, 16])):
            with self.subTest(pad=pad):
                self.fake.requests.clear()
                self.serve(tiny_gguf(pad=pad))
                self.assertEqual((await self.m.gguf_header("o/r", "m.gguf"))["layers"], 32)
                self.assertEqual(self.ranges(), [f"bytes=0-{n * MB - 1}" for n in want])

    async def test_redirects_are_followed(self):
        self.fake.redirect = True
        self.serve(tiny_gguf())
        self.assertEqual((await self.m.gguf_header("o/r", "m.gguf"))["arch"], "llama")

    async def test_a_header_over_64_mb_is_refused(self):
        self.serve(tiny_gguf(pad=70 * MB))
        with self.assertRaisesRegex(ValueError, "GGUF header larger than 64 MB"):
            await self.m.gguf_header("o/r", "m.gguf")
        self.assertEqual(self.ranges(), [f"bytes=0-{n * MB - 1}" for n in (1, 4, 16, 64)])

    async def test_a_file_that_ends_inside_its_header_is_truncated(self):
        self.serve(tiny_gguf(count=9))
        with self.assertRaisesRegex(ValueError, "truncated GGUF header"):
            await self.m.gguf_header("o/r", "m.gguf")
        self.assertEqual(len(self.fake.requests), 1)

    async def test_not_a_gguf_and_http_errors(self):
        self.serve(b"GGML" + bytes(100))
        with self.assertRaisesRegex(ValueError, "not a GGUF file"):
            await self.m.gguf_header("o/r", "m.gguf")
        self.fake.resolve_status = 404
        with self.assertRaises(httpx.HTTPStatusError):
            await self.m.gguf_header("o/r", "m.gguf")

    async def test_a_server_that_ignores_range_is_not_read_to_the_end(self):
        self.serve(tiny_gguf(pad=3 * MB) + bytes(16 * MB))  # a 19 MB file whose header needs the second, 4 MB read
        self.fake.chunks = 64 * 1024
        await self.m.gguf_header("o/r", "m.gguf")
        self.assertLessEqual(self.fake.sent * 64 * 1024, 5 * MB + 2 * 64 * 1024)  # 1 MB + 4 MB were read, not the 19 MB twice


class CachedTests(ModelsCase):
    async def test_a_value_is_kept_for_its_time_and_recomputed_after_it(self):
        calls = []

        async def fn():
            calls.append(1)
            return len(calls)
        now = [1000.0]
        with mock.patch.object(self.m.time, "time", lambda: now[0]):
            self.assertEqual(await self.m.cached("k", 10, fn), 1)
            now[0] = 1009.9
            self.assertEqual(await self.m.cached("k", 10, fn), 1)
            now[0] = 1010.0  # exactly the lifetime: stale
            self.assertEqual(await self.m.cached("k", 10, fn), 2)
            self.assertEqual(await self.m.cached(("other", 1), 10, fn), 3)  # another key has its own entry
            self.assertEqual(await self.m.cached("k", 10, fn), 2)

    async def test_a_falsy_value_is_cached_too(self):
        calls = []

        async def fn():
            calls.append(1)
            return None
        await self.m.cached("n", 10, fn)
        await self.m.cached("n", 10, fn)
        self.assertEqual(len(calls), 1)


class VisionTests(ModelsCase):
    """Whether the chat model reads pictures: what llama-server says about it, and what its projector adds to the fit check."""

    def listing(self, path, *items):
        self.fake.router[f"GET {path}"] = (200, {"data": [{"id": i, **({"architecture": {"input_modalities": mods}} if mods is not None else {})} for i, mods in items]})

    async def test_the_modalities_llama_server_reports_decide(self):
        self.patch(self.m, "resolve_model", lambda: asyncio.sleep(0, "Org/M:Q4"))
        for mods, want in ((["text", "image"], True), (["text"], False), (None, None)):
            self.listing("/v1/models", ("org/m:q4", mods))  # the id is matched without regard to case
            self.assertIs(await self.m.vision_support(), want, mods)

    async def test_the_router_listing_is_the_second_place_to_look(self):
        self.patch(self.m, "resolve_model", lambda: asyncio.sleep(0, "m"))
        self.listing("/v1/models", ("m", None))
        self.listing("/models", ("m", ["text", "image"]))
        self.assertIs(await self.m.vision_support(), True)

    async def test_when_nothing_is_known_it_is_none_never_an_error(self):
        async def none(): raise RuntimeError("no model")
        self.patch(self.m, "resolve_model", none)
        self.assertIsNone(await self.m.vision_support())
        self.patch(self.m, "resolve_model", lambda: asyncio.sleep(0, "m"))
        self.fake.router["GET /v1/models"] = (500, "boom")
        self.assertIsNone(await self.m.vision_support())
        self.fake.down.add("llama")
        self.assertIsNone(await self.m.vision_support())

    def test_the_projector_a_repo_brings(self):
        f = lambda *names: [{"path": n, "size": i + 1} for i, n in enumerate(names)]
        self.assertIsNone(self.m.vision_projector(f("m-Q4.gguf")))
        self.assertEqual(self.m.vision_projector(f("m-Q4.gguf", "mmproj-m-Q8_0.gguf", "mmproj-m-F16.gguf", "mmproj-m-F32.gguf"))["path"], "mmproj-m-F16.gguf")
        self.assertEqual(self.m.vision_projector(f("mmproj-a-Q8_0.gguf", "mmproj-a-Q4_0.gguf"))["path"], "mmproj-a-Q4_0.gguf")  # no 16-bit one: the largest
        self.assertIsNone(self.m.vision_projector(f("mmproj-notes.md")))
        self.patch(self.m, "NO_VISION", True)
        self.assertIsNone(self.m.vision_projector(f("mmproj-m-F16.gguf")))

    async def test_the_projector_is_part_of_what_a_model_needs(self):
        async def machine(): return {"gpu": {"name": "G", "total_mb": 8000, "used_mb": 0}, "usable_mb": 6976, "ram_avail_mb": 16000, "disk_free_mb": 100000,
                                     "model_loaded": False, "others_mb": 0}
        self.patch(self.m, "machine", machine)
        self.fake.files = [("m-Q4_K_M.gguf", 4 * GB), ("m-mmproj-F16.gguf", GB)]
        self.fake.blobs = {"m-Q4_K_M.gguf": tiny_gguf()}
        with_projector = (await self.m.check_repo("o/r"))["quants"][0]
        self.patch(self.m, "NO_VISION", True)
        without = (await self.m.check_repo("o/r"))["quants"][0]
        self.assertEqual((with_projector["vision_mb"], without["vision_mb"]), (round(GB / MB), 0))
        self.assertAlmostEqual(with_projector["need_mb"] - without["need_mb"], GB / MB, delta=1)  # both are rounded


class CheckRepoTests(ModelsCase):
    HW = {"gpu": {"name": "G", "total_mb": 8000, "used_mb": 0}, "usable_mb": 6976, "ram_avail_mb": 16000, "disk_free_mb": 100000,
          "model_loaded": False, "others_mb": 0}

    def setUp(self):
        super().setUp()

        async def machine(): return dict(self.HW)
        self.patch(self.m, "machine", machine)
        self.fake.files = [("m-Q8_0.gguf", 8 * GB), ("m-Q4_K_M.gguf", 4 * GB), ("m-mmproj-F16.gguf", GB), ("README.md", 1)]
        self.fake.blobs = {"m-Q4_K_M.gguf": tiny_gguf()}

    async def test_a_repo_is_listed_quant_by_quant_with_the_architecture_of_the_smallest(self):
        r = await self.m.check_repo("o/r")
        self.assertEqual((r["repo"], r["ctx"], r["kv_type"], r["arch_error"]), ("o/r", self.m.CTX_SIZE, self.m.KV_TYPE, None))
        self.assertEqual((r["arch"]["arch"], r["arch"]["layers"]), ("llama", 32))
        self.assertEqual(r["hardware"], self.HW)
        self.assertEqual([q["tag"] for q in r["quants"]], ["Q4_K_M", "Q8_0"])
        q = r["quants"][0]
        self.assertEqual((q["id"], q["size_mb"], q["shards"], q["disk_ok"]), ("o/r:Q4_K_M", round(4 * GB / MB), 1, True))
        self.assertIn("verdict", q)
        self.assertEqual(self.fake.requests[-1].url.path, "/o/r/resolve/main/m-Q4_K_M.gguf")  # the header of the smallest quant's first file

    async def test_the_header_is_read_from_the_first_shard_of_the_smallest_quant(self):
        self.fake.files = [("m-Q4_K_M-00002-of-00002.gguf", GB), ("m-Q4_K_M-00001-of-00002.gguf", GB), ("m-Q8_0.gguf", 8 * GB)]
        self.fake.blobs = {"m-Q4_K_M-00001-of-00002.gguf": tiny_gguf()}
        r = await self.m.check_repo("o/r")
        self.assertEqual((r["arch"]["arch"], r["quants"][0]["shards"]), ("llama", 2))
        self.assertEqual(self.fake.requests[-1].url.path, "/o/r/resolve/main/m-Q4_K_M-00001-of-00002.gguf")

    async def test_the_disk_needs_the_size_plus_one_gb(self):
        size_mb = 4 * GB / MB
        for free, ok in ((size_mb + 1024, True), (size_mb + 1023, False)):
            with self.subTest(free=free):
                self.HW = {**self.HW, "disk_free_mb": free}
                self.assertEqual((await self.m.check_repo("o/r"))["quants"][0]["disk_ok"], ok)

    async def test_a_repo_without_gguf_files(self):
        self.fake.files = [("README.md", 1), ("m-mmproj-F16.gguf", 1)]
        await self.http_error(404, self.m.check_repo("o/r"), "no GGUF files found in this repo")

    async def test_a_header_that_cannot_be_read_is_reported_and_the_list_still_comes(self):
        self.fake.resolve_status = 500
        r = await self.m.check_repo("o/r")
        self.assertIsNone(r["arch"])
        self.assertIn("500", r["arch_error"])
        self.assertEqual(len(r["arch_error"]), 120)  # the message of the HTTP error is longer: cut at 120
        self.assertEqual([q["tag"] for q in r["quants"]], ["Q4_K_M", "Q8_0"])
        self.assertFalse(r["quants"][0]["kv_known"])
        self.fake.resolve_status = None
        self.fake.blobs = {"m-Q4_K_M.gguf": b"GGML" + bytes(50)}
        self.m._CACHE.clear()
        self.assertEqual((await self.m.check_repo("o/r"))["arch_error"], "not a GGUF file")

    async def test_the_listing_and_the_header_are_cached_for_different_times(self):
        seen = []
        real = self.m.cached

        async def spy(key, ttl, fn):
            seen.append((key, ttl))
            return await real(key, ttl, fn)
        with mock.patch.object(self.m, "cached", spy):
            await self.m.check_repo("o/r")
            await self.m.check_repo("o/r")
        self.assertEqual(seen[:2], [(("files", "o/r"), 300), (("arch", "o/r"), 3600)])
        self.assertEqual(len(self.fake.requests), 2)  # the second call came from the cache


class DiskTableTests(ModelsCase):
    """Qwen4 ships its n-gram table as a last shard that llama.cpp reads from disk: it is on disk, not in memory."""

    def setUp(self):
        super().setUp()

        async def machine(): return dict(CheckRepoTests.HW)
        self.patch(self.m, "machine", machine)
        self.first, self.last = "m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf"
        self.fake.files = [(self.first, 20 * GB), (self.last, 12 * GB)]
        self.fake.blobs = {self.first: gguf(text("general.architecture", "qwen4exp")), self.last: shard("per_layer_token_embd.weight")}

    async def quant(self):
        self.m._CACHE.clear()
        return (await self.m.check_repo("o/r"))["quants"][0]

    async def test_the_table_does_not_count_as_memory_but_still_as_disk_space(self):
        q = await self.quant()
        self.assertEqual((q["weights_mb"], q["table_mb"], q["size_mb"]), (round(20 * GB / MB), round(12 * GB / MB), round(32 * GB / MB)))
        self.patch(self.m, "machine", mock.AsyncMock(return_value={**CheckRepoTests.HW, "disk_free_mb": 25 * GB / MB}))
        self.assertFalse((await self.quant())["disk_ok"])

    async def test_a_last_shard_with_weights_in_it_counts(self):
        for tensors in (("blk.0.attn_k.weight",), ("per_layer_token_embd.weight", "blk.0.attn_k.weight")):
            with self.subTest(tensors=tensors):
                self.fake.blobs[self.last] = shard(*tensors)
                q = await self.quant()
                self.assertEqual((q["weights_mb"], q["table_mb"]), (round(32 * GB / MB), 0))

    async def test_an_unreadable_shard_counts(self):
        for blob in (b"GGML" + bytes(40), shard("per_layer_token_embd.weight")[:20]):
            with self.subTest(blob=blob[:4]):
                self.fake.blobs[self.last] = blob
                self.assertEqual((await self.quant())["table_mb"], 0)

    async def test_a_table_llama_cpp_would_load_whole_counts(self):
        self.fake.files = [(self.first, 20 * GB), (self.last, 4 << 30)]
        self.assertEqual((await self.quant())["table_mb"], 0)

    async def test_other_architectures_are_not_probed(self):
        self.fake.blobs[self.first] = tiny_gguf()
        self.assertEqual((await self.quant())["table_mb"], 0)
        self.assertNotIn(self.last, " ".join(r.url.path for r in self.fake.requests))


    async def test_the_id_is_the_one_llama_server_lists_the_download_under(self):
        self.fake.files = [("UD-Q4_K_XL/m-UD-Q4_K_XL.gguf", GB), ("m-Q8_0.gguf", 2 * GB), ("UD-Q8_0/m-UD-Q8_0.gguf", 3 * GB)]
        self.fake.blobs = {"UD-Q4_K_XL/m-UD-Q4_K_XL.gguf": tiny_gguf()}
        self.assertEqual([(q["tag"], q["id"]) for q in (await self.m.check_repo("o/r"))["quants"]],
                         [("UD-Q4_K_XL", "o/r:Q4_K_XL"), ("Q8_0", "o/r:Q8_0"), ("UD-Q8_0", "o/r:UD-Q8_0")])


class EndpointTests(ModelsCase):
    async def test_hardware_and_the_model_list(self):
        async def machine(): return {"gpu": None}
        with mock.patch.object(self.m, "machine", machine):
            self.assertEqual(await self.m.api_hardware(), {"gpu": None})
        self.models_json(("a", "loaded"))
        self.m.save_settings({"model": "a"})
        self.assertEqual(await self.m.api_models(), {"models": [{"id": "a", "status": "loaded", "failed": False}], "selected": "a", "ctx": self.m.CTX_SIZE})
        self.assertNotIn("reload", self.fake.requests[0].url.params)  # no reload unless asked
        await self.m.api_models(reload=1)
        self.assertEqual(self.fake.requests[-1].url.params.get("reload"), "1")

    async def test_quants_checks_the_repo_name_first(self):
        seen = []

        async def check(repo):
            seen.append(repo)
            return {"repo": repo}
        with mock.patch.object(self.m, "check_repo", check):
            self.assertEqual(await self.m.api_quants(" o/r "), {"repo": "o/r"})
            await self.http_error(400, self.m.api_quants("nonsense"), "owner/repo")
        self.assertEqual(seen, ["o/r"])

    async def test_select_loads_an_installed_model_and_remembers_it(self):
        self.m.save_settings({"keep": 1})
        self.models_json(("Org/Model:Q4", "unloaded"), ("busy", "downloading"))
        self.assertEqual(await self.m.api_select(self.m.IdBody(id="org/model:q4")), {"selected": "Org/Model:Q4"})  # the spelling of the router wins
        self.assertEqual(self.m.load_settings(), {"keep": 1, "model": "Org/Model:Q4"})
        load = [r for r in self.fake.requests if r.url.path == "/models/load"]
        self.assertEqual([json.loads(r.content) for r in load], [{"model": "Org/Model:Q4"}])

    async def test_select_of_a_model_that_is_not_there_or_still_downloading(self):
        self.models_json(("busy", "downloading"))
        for mid in ("busy", "nope"):
            with self.subTest(mid=mid):
                await self.http_error(404, self.m.api_select(self.m.IdBody(id=mid)), "that model is not installed")
        self.assertFalse(self.settings.exists())

    async def test_select_does_not_reload_a_model_that_is_up(self):
        for status in ("loaded", "loading"):
            with self.subTest(status=status):
                self.fake.requests.clear()
                self.models_json(("a", status))
                self.assertEqual(await self.m.api_select(self.m.IdBody(id="a")), {"selected": "a"})
                self.assertEqual(self.fake.calls(), ["GET /models"])
        self.assertEqual(self.m.selected_model(), "a")

    async def test_a_failing_load_still_selects_the_model_and_says_why(self):
        self.models_json(("a", "unloaded"))
        self.fake.router["POST /models/load"] = (500, "out of memory")
        self.assertEqual(await self.m.api_select(self.m.IdBody(id="a")), {"selected": "a", "load_error": "out of memory"})
        self.assertEqual(self.m.selected_model(), "a")

    def quant(self, **kw):
        return {"tag": "Q4_K_M", "id": "o/r:Q4_K_M", "size_mb": 100, "disk_ok": True, "verdict": "fits", **kw}

    async def download(self, quants, repo="o/r", quant="Q4_K_M", force=False):
        async def check(r): return {"quants": quants}
        with mock.patch.object(self.m, "check_repo", check):
            return await self.m.api_download(self.m.DownloadBody(repo=repo, quant=quant, force=force))

    def test_a_download_request_does_not_force_by_default(self):
        self.assertIs(self.m.DownloadBody(repo="o/r", quant="Q4_K_M").force, False)

    async def test_a_download_is_started_in_the_router_and_tracked(self):
        self.assertEqual(await self.download([self.quant()], quant="q4_k_m"), {"id": "o/r:Q4_K_M"})
        post = [r for r in self.fake.requests if r.method == "POST"]
        self.assertEqual([(r.url.path, json.loads(r.content)) for r in post], [("/models", {"model": "o/r:Q4_K_M"})])
        self.assertEqual(self.m.LIVE["o/r:Q4_K_M"], {"state": "downloading", "done": 0, "total": 100 * MB})

    async def test_a_download_is_refused_before_anything_is_started(self):
        await self.http_error(400, self.download([self.quant()], repo="nonsense"), "owner/repo")
        for bad in ("Q4 K", "Q4/../x", "", "Q4;"):
            with self.subTest(quant=bad):
                await self.http_error(400, self.download([self.quant()], quant=bad), "bad quant")
        await self.http_error(404, self.download([self.quant()], quant="Q8_0"), "that quant is not in the repo")
        await self.http_error(409, self.download([self.quant(disk_ok=False)]), "not enough free disk space")
        await self.http_error(409, self.download([self.quant(disk_ok=False, verdict="no")]), "not enough free disk space")  # disk first
        await self.http_error(409, self.download([self.quant(verdict="no")]), "does not fit in memory")
        self.assertEqual((self.fake.requests, self.m.LIVE), ([], {}))

    async def test_force_downloads_a_model_that_does_not_fit(self):
        self.assertEqual(await self.download([self.quant(verdict="no")], force=True), {"id": "o/r:Q4_K_M"})
        self.assertEqual(await self.download([self.quant(verdict="tight")]), {"id": "o/r:Q4_K_M"})  # only "no" needs the confirmation

    async def test_a_router_error_leaves_no_download_behind(self):
        self.fake.router["POST /models"] = (500, "nope")
        await self.http_error(500, self.download([self.quant()]), "nope")
        self.assertEqual(self.m.LIVE, {})

    async def test_cancel_unloads_and_forgets(self):
        self.m.LIVE["a"] = {"state": "downloading"}
        self.assertEqual(await self.m.api_cancel(self.m.IdBody(id="a")), {"ok": True})
        self.assertEqual([(r.url.path, json.loads(r.content)) for r in self.fake.requests], [("/models/unload", {"model": "a"})])
        self.assertEqual(self.m.LIVE, {})
        self.m.LIVE["b"] = {"state": "downloading"}
        self.fake.router["POST /models/unload"] = (500, "no")
        await self.http_error(500, self.m.api_cancel(self.m.IdBody(id="b")))
        self.assertIn("b", self.m.LIVE)  # the router still has it: keep showing it

    async def test_dismiss_only_forgets_a_message(self):
        self.m.LIVE["a"] = {"state": "failed", "message": "x"}
        self.assertEqual(await self.m.api_dismiss(self.m.IdBody(id="a")), {"ok": True})
        self.assertEqual((self.m.LIVE, self.fake.requests), ({}, []))
        await self.m.api_dismiss(self.m.IdBody(id="never-there"))

    async def test_delete_removes_the_model_and_the_selection_that_pointed_at_it(self):
        self.m.save_settings({"model": "a", "keep": 1})
        self.m.LIVE["a"] = {"state": "failed"}
        self.assertEqual(await self.m.api_delete("a"), {"ok": True})
        req = self.fake.requests[0]
        self.assertEqual((req.method, req.url.path, req.url.params["model"]), ("DELETE", "/models", "a"))
        self.assertEqual((self.m.load_settings(), self.m.LIVE), ({"keep": 1}, {}))

    async def test_deleting_another_model_leaves_the_selection(self):
        self.m.save_settings({"model": "a"})
        before = self.settings.stat().st_mtime_ns
        await self.m.api_delete("b")
        self.assertEqual((self.m.load_settings(), self.settings.stat().st_mtime_ns), ({"model": "a"}, before))

    async def test_a_router_error_keeps_the_selection(self):
        self.m.save_settings({"model": "a"})
        self.fake.router["DELETE /models"] = (404, "no such model")
        await self.http_error(404, self.m.api_delete("a"), "no such model")
        self.assertEqual(self.m.selected_model(), "a")


if __name__ == "__main__":
    unittest.main()
