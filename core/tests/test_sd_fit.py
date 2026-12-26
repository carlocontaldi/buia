"""sdmodels.py: the fit verdict and the GPU memory it is measured against, flag parsing, checkpoint numbers, custom models (their files, their
validation and the list they are saved to) and the server restart.
Run: python -m unittest discover -s tests"""
import copy
import json
import os
import subprocess  # nosec B404
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from test_sd_custom import HAVE, fake_header, httpx, load_sdmodels
import asyncio
import struct

MB = 1024 * 1024


@unittest.skipUnless(HAVE, "needs fastapi and httpx")
class SdFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.sd = load_sdmodels()
        cls.sd.SD_DIR = Path(cls.tmp.name)
        cls.sd.ENGINE_FILE = cls.sd.SD_DIR / "active-video.engine"
        cls.sd.CUSTOM_FILE = cls.sd.SD_DIR / "custom.json"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # fit verdict: usable VRAM = vram - 512, free RAM above 1536 MB can take the overflow
    def fit(self, need, ram=None, vram=10512):
        return self.sd.fit_result(need, vram, "estimate", "ref", ram)

    def test_nothing_to_say_without_a_size_or_a_gpu(self):
        for need, vram in ((0, 8000), (None, 8000), (1000, 0), (1000, None)):
            self.assertIsNone(self.sd.fit_result(need, vram, "estimate", "ref"))

    def test_verdict_edges_with_10000_mb_usable(self):
        cases = [(9000, None, "fits"), (9001, None, "tight"), (10000, None, "tight"), (10001, None, "offload"),
                 (10001, 1537, "offload"), (10001, 1536, "no"), (10001, 0, "no"), (12000, 1536 + 2000, "offload"), (12000, 1536 + 1999, "no")]
        for need, ram, verdict in cases:
            with self.subTest(need=need, ram=ram):
                self.assertEqual(self.fit(need, ram)["verdict"], verdict)

    def test_fields_of_the_result(self):
        r = self.sd.fit_result(9000.6, 10512, "exact", "the ref", 5000)
        self.assertEqual((r["need_mb"], r["vram_mb"], r["fits"], r["basis"], r["ref"]), (9001, 10512, True, "exact", "the ref"))
        self.assertFalse(self.fit(10001, 99999)["fits"])
        self.assertTrue(self.fit(10000)["fits"])

    def test_reasons(self):
        self.assertIn("room to spare", self.fit(9000)["reason"])
        self.assertIn("little headroom", self.fit(9500)["reason"])
        self.assertIn("could not be read", self.fit(11000)["reason"])
        for over, gb in ((2611, "2.5"), (2612, "2.6")):
            with self.subTest(over=over):
                self.assertIn(f"about {gb} GB would move to RAM", self.fit(10000 + over, ram=1536 + over)["reason"])
                self.assertIn(f"short by about {gb} GB", self.fit(10000 + over + 1000, ram=1536 + 1000)["reason"])

    # GPU memory: GPU_VRAM_MB, else nvidia-smi
    def vram(self, env=None, prints="", code=0, error=None):
        """(vram_mb() before anything is cached, the programs it started). nvidia-smi is a Python one-liner run by the real
        subprocess.run with the module's own options (except a longer time limit), so the output has to be captured."""
        real, started = subprocess.run, []
        def run(cmd, **kw):
            started.append(cmd[0])
            if error:
                raise error
            kw["timeout"] = 60  # a loaded machine can take more than 5 s to start Python
            return real([sys.executable, "-c", f"import sys; sys.stdout.write({prints!r}); sys.exit({code})"], **kw)
        with mock.patch.dict(os.environ), mock.patch.object(self.sd, "_VRAM", None), mock.patch.object(self.sd.subprocess, "run", run):
            os.environ.pop("GPU_VRAM_MB", None)
            if env is not None:
                os.environ["GPU_VRAM_MB"] = env
            return asyncio.run(self.sd.vram_mb()), started

    def test_gpu_vram_mb_is_used_without_starting_nvidia_smi(self):
        self.assertEqual(self.vram(env="6000", prints="8192\n"), (6000, []))

    def test_nvidia_smi_is_asked_when_gpu_vram_mb_gives_no_size(self):
        for env in (None, "", "0", "lots"):
            with self.subTest(env=env):
                self.assertEqual(self.vram(env=env, prints="8192\n"), (8192, ["nvidia-smi"]))

    def test_with_two_gpus_the_first_one_counts(self):  # the flags put the model on cuda0
        self.assertEqual(self.vram(prints="8192\n24576\n")[0], 8192)

    def test_vram_is_0_when_nvidia_smi_cannot_tell(self):
        for case in ({"error": FileNotFoundError()}, {"error": subprocess.TimeoutExpired("nvidia-smi", 5)}, {"prints": ""},
                     {"prints": "NVIDIA-SMI has failed\n", "code": 9}):
            with self.subTest(**case):
                self.assertEqual(self.vram(**case)[0], 0)

    # the fit of a whole model
    def fit_for(self, p, sizes, vram=24000):
        with mock.patch.object(self.sd, "_VRAM", vram), mock.patch.object(self.sd, "read_ram_mb", lambda: None):
            return asyncio.run(self.sd.fit_for(p, sizes))

    def test_a_model_that_is_not_streamed_is_measured_by_its_file_size(self):
        p = self.sd.make_custom("o/r", "mine.safetensors", "sdxl")  # no header numbers, and the SDXL flags do not stream
        t = self.sd.TEMPLATES["sdxl"]
        r = self.fit_for(p, [4000 * MB])
        self.assertEqual((r["need_mb"], r["source"], r["basis"]), (4000 + t["resident_mb"], "file size", t["basis"]))
        self.assertIsNone(self.fit_for(p, [None]))  # size unknown
        self.assertIsNone(self.fit_for(p, [4000 * MB], vram=0))  # GPU unknown

    def test_cogvideox_adds_its_compute_buffer_to_the_transformer_and_vae(self):
        p = self.sd.preset("cogvideox-2b")
        weights = {"transformer/diffusion_pytorch_model.safetensors": 3000, "vae/diffusion_pytorch_model.safetensors": 400}
        r = self.fit_for(p, [weights.get(f[1], 5000) * MB for f in p["files"]])
        self.assertEqual(r["need_mb"], 3400 + self.sd.TEMPLATES["cogvideox-2b"]["resident_mb"])
        self.assertNotIn("source", r)
        self.assertIsNone(self.fit_for(p, [None] * len(p["files"])))

    def test_a_streamed_model_names_no_size_source(self):
        p = self.sd.preset("z-image-turbo")
        self.assertNotIn("source", self.fit_for(p, [None] * len(p["files"])))

    def test_the_ram_of_the_loaded_chat_model_counts_because_a_job_unloads_it(self):
        # measured: 5B I2V ran while the loaded chat model left MemAvailable at 2113 MB, and the check said "may not fit"
        p = self.sd.preset("cogvideox-5b-i2v")
        sizes = [11552 * MB if "transformer/diffusion_pytorch_model-00001" in f[1] else 0 for f in p["files"]]
        for ram_free, verdict in ((9789, "offload"), (0, "no")):  # machine() with a chat model loaded, and without
            async def machine(free=ram_free):
                return {"ram_free_mb": free}
            with self.subTest(ram_free=ram_free), mock.patch.object(self.sd, "_VRAM", 8151), \
                    mock.patch.object(self.sd, "read_ram_mb", lambda: 2113), mock.patch.object(self.sd.models, "machine", machine):
                self.assertEqual(asyncio.run(self.sd.fit_for(p, sizes))["verdict"], verdict)

    # restart
    def test_a_restart_moves_the_time_forward_even_when_it_is_already_ahead_of_the_clock(self):
        f = self.sd.SD_DIR / "active-video.args"
        f.write_text("--steps 8\n", encoding="utf-8")
        self.addCleanup(f.unlink)
        ahead = int(time.time()) + 3600
        os.utime(f, (ahead, ahead))
        self.sd.restart_server("video")
        self.assertGreater(f.stat().st_mtime, ahead)  # sd-run.sh restarts on a new time only
        self.assertEqual(f.read_text(encoding="utf-8"), "--steps 8\n")

    # flags
    def test_max_vram_flag(self):
        f = self.sd.max_vram_mb
        self.assertIsNone(f(""))
        self.assertIsNone(f(None))
        self.assertIsNone(f("--max-vram cpu=4G"))
        self.assertIsNone(f("--max-vram xcuda0=4G"))
        self.assertEqual(f("--max-vram cuda0=4G"), 4096)
        self.assertEqual(f("--max-vram cuda0=1.5g"), 1536)
        self.assertEqual(f("--max-vram cuda0=512m"), 512)
        self.assertEqual(f("--max-vram cuda0=512M"), 512)
        self.assertEqual(f("--max-vram cuda0=2"), 2048)  # no unit means GB
        self.assertEqual(f("-x 1 --max-vram cpu=1G,cuda0=3g"), 3072)

    def test_backend_flags_are_split_at_the_first_equals_sign(self):
        self.assertEqual(self.sd.backend_map("--b a=b=c", "--b"), {"a": "b=c"})
        self.assertEqual(self.sd.backend_map("--b Cuda0=Y,vae=Cpu,junk", "--b"), {"cuda0": "y", "vae": "cpu"})
        self.assertEqual(self.sd.backend_map("--other a=b", "--b"), {})
        self.assertEqual(self.sd.backend_map("x--b a=b", "--b"), {})
        self.assertEqual(self.sd.arg_value("-a 1 --b  two --c 3", "--b"), "two")

    def test_free_ram_from_proc_meminfo(self):
        def ram(text=None, error=None):
            read = mock.Mock(side_effect=error) if error else mock.Mock(return_value=text)
            with mock.patch.object(self.sd.Path, "read_text", read):
                return self.sd.read_ram_mb()
        self.assertEqual(ram("MemTotal: 9 kB\nMemAvailable:  4096000 kB\n"), 4000)
        self.assertEqual(ram("MemAvailable: 1048575 kB"), 1023)
        self.assertIsNone(ram("MemTotal: 9 kB\nMemFree: 1 kB\n"))
        self.assertIsNone(ram("MemAvailable: lots kB"))
        self.assertIsNone(ram("MemAvailable:"))
        self.assertIsNone(ram(error=OSError()))

    # paths of files in a repo
    def test_destination_of_a_file(self):
        root = Path(self.tmp.name).resolve()
        self.assertEqual(self.sd.dest(("o/r", "sub/dir/model.gguf")), root / "model.gguf")
        self.assertEqual(self.sd.dest(("o/r", "sub/model.gguf", "mine/x.gguf")), root / "mine" / "x.gguf")
        for raw in ("../x", "a/../x", "a//x", "./x", "a\\x", "C:/x", "x\x00y", ""):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.sd.dest(("o/r", "m.gguf", raw))

    def test_repo_and_path_from_what_the_user_pastes(self):
        c = self.sd.clean_repo
        self.assertEqual(c("a/b"), "a/b")
        self.assertEqual(c("  https://huggingface.co/a/b/tree/main/sub "), "a/b")
        self.assertEqual(c("http://huggingface.co/a/b/resolve/main/x.gguf"), "a/b")  # a pasted link, never requested; DevSkim: ignore DS137138
        self.assertEqual(c("a/b/"), "a/b")
        for bad in ("", "a", "a/b/c", "a/../b", "https://example.com/a/b"):
            with self.subTest(bad=bad), self.assertRaises(self.sd.HTTPException) as e:
                c(bad)
            self.assertEqual(e.exception.status_code, 400)
        p = self.sd.clean_path
        self.assertEqual(p(" /sub/model.gguf/ "), "sub/model.gguf")
        for bad in ("", "/", "a\\b", "a/../b", "..", "a b", "a*b", "a?b", "a[1]b"):
            with self.subTest(bad=bad), self.assertRaises(self.sd.HTTPException) as e:
                p(bad)
            self.assertEqual(e.exception.status_code, 400)

    # checkpoints
    def test_checkpoint_numbers(self):
        h = fake_header("sd15")
        info = self.sd.checkpoint_info(h)
        self.assertEqual(info["parts_mb"], {"diffusion": 2001, "te": 235, "vae": 80, "other": 0})
        self.assertEqual(info["mb"], 2316)
        self.assertEqual(info["params"], 320 * 4 * 9 + 320 * 320 * 9 + 1280 * 1280 + 512 * 4 * 9 + 49408 * 768)
        self.assertEqual(info["dtype"], "F16")
        h["other.weight"] = {"dtype": "F32", "shape": [10 ** 8], "data_offsets": [0, MB]}  # most elements decide the dtype, not the byte count
        info = self.sd.checkpoint_info(h)
        self.assertEqual((info["dtype"], info["parts_mb"]["other"], info["mb"]), ("F32", 1, 2317))

    def test_a_header_with_a_broken_tensor_is_not_a_checkpoint(self):
        for broken in ({"dtype": "F16", "shape": [1]}, {"dtype": "F16", "shape": ["x"], "data_offsets": [0, 1]},
                       {"dtype": "F16", "shape": [1], "data_offsets": [0]}, {"dtype": "F16", "shape": [1], "data_offsets": None}):
            h = fake_header("sd15")
            h["broken"] = broken
            with self.subTest(broken=broken):
                self.assertIsNone(self.sd.checkpoint_info(h))

    def test_other_tensors_and_metadata_are_ignored(self):
        h = fake_header("sd15")
        h["note"] = "a string, not a tensor"
        h["no_shape"] = {"dtype": "F16"}
        self.assertEqual(self.sd.checkpoint_info(h)["mb"], 2316)

    def test_which_files_of_a_repo_are_worth_reading(self):
        c = self.sd.checkpoint_candidate
        self.assertTrue(c("model.safetensors", 1024 * MB))
        self.assertTrue(c("Dir/Model.SafeTensors", 5000 * MB))
        self.assertFalse(c("model.safetensors", 1024 * MB - 1))
        self.assertFalse(c("model.ckpt", 5000 * MB))
        for folder in ("vae", "unet", "text_encoder", "text_encoder2", "transformer", "safety_checker", "controlnet", "lora", "loras", "embeddings"):
            with self.subTest(folder=folder):
                self.assertFalse(c(f"{folder}/model.safetensors", 5000 * MB))
                self.assertFalse(c(f"sub/{folder.upper()}/model.safetensors", 5000 * MB))
        self.assertTrue(c("vae_model.safetensors", 5000 * MB))

    # reading a safetensors header over HTTP
    def read_header(self, blob):
        seen = []
        def handler(request):
            seen.append(request.headers["range"])
            lo, hi = (int(x) for x in request.headers["range"].split("=")[1].split("-"))
            return httpx.Response(206, content=blob[lo:hi + 1])
        real = httpx.AsyncClient
        factory = lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
        with mock.patch.object(self.sd.httpx, "AsyncClient", factory):
            try:
                return asyncio.run(self.sd.read_checkpoint("o/r", "m.safetensors")), seen
            except ValueError as e:
                return str(e), seen

    def test_header_sizes_at_the_edges(self):
        def blob(n, body=b"{}"):
            return struct.pack("<Q", n) + body + b" " * (n - len(body))
        first = 1 << 20
        self.assertEqual(self.read_header(b"1234567"), ("not a safetensors file", ["bytes=0-1048575"]))
        self.assertEqual(self.read_header(struct.pack("<Q", 1) + b"{")[0], "unreasonable safetensors header")
        self.assertEqual(self.read_header(blob(2))[0], None)  # a valid, empty header: not a checkpoint
        self.assertEqual(self.read_header(struct.pack("<Q", self.sd.ST_HEADER_MAX + 1))[0], "unreasonable safetensors header")
        self.assertEqual(self.sd.ST_HEADER_MAX, 16 << 20)
        self.assertEqual(self.read_header(blob(first - 8)), (None, ["bytes=0-1048575"]))  # ends exactly at the end of the first read
        self.assertEqual(self.read_header(blob(first - 7)), (None, ["bytes=0-1048575", f"bytes=0-{first}"]))
        self.assertEqual(self.read_header(blob(first - 7)[:-1])[0], "truncated safetensors header")
        self.assertEqual(self.read_header(blob(self.sd.ST_HEADER_MAX)[:20] + b"x" * 5)[0], "truncated safetensors header")
        self.assertIsNone(self.read_header(struct.pack("<Q", 4) + b"[1] ")[0])  # JSON that is not an object

    def test_bytes_after_the_header_are_not_part_of_it(self):
        raw = json.dumps(fake_header("sd15")).encode()
        info, seen = self.read_header(struct.pack("<Q", len(raw)) + raw + b"\x01tensor data" * 10)
        self.assertEqual(info["family"], "sd15")
        self.assertEqual(len(seen), 1)

    def test_checkpoint_of_caches_for_an_hour_and_turns_failures_into_none(self):
        calls = []
        async def cached(key, ttl, fn):
            calls.append((key, ttl))
            return await fn()
        async def good(repo, path): return {"family": "sd15"}
        async def bad_file(repo, path): raise ValueError("not a safetensors file")
        async def offline(repo, path): raise httpx.ConnectError("offline")
        with mock.patch.object(self.sd.models, "cached", cached):
            with mock.patch.object(self.sd, "read_checkpoint", good):
                self.assertEqual(asyncio.run(self.sd.checkpoint_of("o/r", "m.safetensors")), {"family": "sd15"})
            self.assertEqual(calls, [(("sd-st", "o/r", "m.safetensors"), 3600)])
            for failing in (bad_file, offline):
                with mock.patch.object(self.sd, "read_checkpoint", failing):
                    self.assertIsNone(asyncio.run(self.sd.checkpoint_of("o/r", "m.safetensors")))

    def test_the_head_fetch_stops_reading_once_it_has_enough(self):
        chunks = []
        class Stream:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            def raise_for_status(self): pass
            async def aiter_bytes(self):
                for _ in range(10):
                    chunks.append(1)
                    yield b"x" * 4
        class Client:
            def stream(self, *a, **kw): return Stream()
        self.assertEqual(asyncio.run(self.sd.fetch_head(Client(), "u", 8)), b"x" * 8)
        self.assertEqual(len(chunks), 2)  # stopped at exactly n bytes
        chunks.clear()
        self.assertEqual(asyncio.run(self.sd.fetch_head(Client(), "u", 6)), b"x" * 6)  # and never returns more than n

    # custom models
    def valid(self):
        return self.sd.make_custom("city96/FLUX.1-schnell-gguf", "flux1-schnell-Q4_K_S.gguf", "flux1-schnell")

    def test_the_repo_file_takes_the_place_of_the_model_file_of_its_family(self):
        for fam, flag in (("z-image-turbo", "--diffusion-model"), ("wan21-t2v-1.3b", "--diffusion-model"),
                          ("wan22-ti2v-5b", "--diffusion-model"), ("flux1-schnell", "--diffusion-model"), ("sdxl", "-m"), ("sd15", "-m")):
            with self.subTest(family=fam):
                p = self.sd.make_custom("o/r", "dir/mine.gguf", fam)
                self.assertEqual(self.sd.arg_value(p["args"], flag), f"/models/custom/{p['id']}/mine.gguf")
                self.assertEqual(p["files"][0][:2], ("o/r", "dir/mine.gguf"))
                self.assertEqual(p["files"][1:], self.sd.base(fam)["files"][1:])  # the companion files stay
                self.assertEqual(p["name"], "r (mine.gguf)")  # repo and file name, without the owner or the folders

    def test_owner_and_repo_names_are_at_most_96_characters(self):
        self.assertTrue(self.sd.valid_repo("o" * 96 + "/" + "r" * 96))
        for repo in ("o" * 97 + "/r", "o/" + "r" * 97):
            with self.subTest(repo=repo):
                self.assertFalse(self.sd.valid_repo(repo))

    def test_a_destination_outside_the_models_folder_is_refused(self):
        entry = self.valid()
        with mock.patch.object(self.sd, "inside_sd", return_value=False):
            self.assertFalse(self.sd.custom_ok(entry))

    def test_a_path_that_cannot_be_resolved_is_not_inside_the_models_folder(self):
        for error in (OSError, RuntimeError):  # RuntimeError: how Python 3.12 reports a symlink loop
            with self.subTest(error=error.__name__):
                self.assertFalse(self.sd.inside_sd(mock.Mock(**{"resolve.side_effect": error})))

    def test_saving_the_custom_list_creates_the_models_folder_and_its_parents(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "data" / "sdmodels"
            with mock.patch.object(self.sd, "SD_DIR", folder), mock.patch.object(self.sd, "CUSTOM_FILE", folder / "custom.json"):
                self.sd.save_custom()
                self.assertTrue((folder / "custom.json").is_file())

    def test_a_valid_custom_model_and_each_way_it_can_be_wrong(self):
        sd = self.sd
        absolute = str(Path(tempfile.gettempdir()).resolve())
        self.assertTrue(sd.custom_ok(self.valid()))
        ok = lambda **ch: sd.custom_ok({**copy.deepcopy(self.valid()), **ch})
        self.assertTrue(ok(info=None))
        self.assertTrue(ok(info={"mb": 100}))
        self.assertTrue(ok(info={"mb": 1.5}))
        self.assertTrue(ok(args=""))
        self.assertTrue(ok(kind="image"))
        first = self.valid()["files"][0]
        self.assertTrue(ok(files=[tuple(first)]))
        self.assertTrue(ok(files=[[first[0], first[1]]]))  # two items: the destination is the file name
        bad = {"custom": False, "family": "nope", "engine": "cogvideo", "info": "x", "kind": "audio", "args": 5, "id": "A_B", "files": []}
        for key, value in bad.items():
            with self.subTest(key=key):
                self.assertFalse(ok(**{key: value}))
        for value in ({"mb": "1"}, {"mb": True}, {"mb": None}, {}, [1]):
            with self.subTest(info=value):
                self.assertFalse(ok(info=value))
        for pid in ("", "a b", "a_b", "ABC", 5, None):
            with self.subTest(id=pid):
                self.assertFalse(ok(id=pid))
        for files in (None, "x", [], {}, [["a/b"]], [["a/b", "x", "y", "z"]], [["a/b", 5]], [["a/b", "x.gguf", 5]], ["a/b"],
                      [["a", "x.gguf"]], [["a/b/c", "x.gguf"]], [["a/..", "x.gguf"]], [["a/b", absolute]], [["a/b", "../x.gguf"]],
                      [["a/b", "x/../y.gguf"]], [["a/b", "x.gguf", absolute]], [["a/b", "x.gguf", "../y.gguf"]], [["a/b", "x.gguf", "d/../y.gguf"]],
                      [["a/b", "x.gguf", "a\\b"]], [first, ["a", "x.gguf"]]):
            with self.subTest(files=files):
                self.assertFalse(ok(files=files))
        for not_a_dict in (None, [], "x", 5):
            self.assertFalse(sd.custom_ok(not_a_dict))
        self.assertFalse(sd.custom_ok({k: v for k, v in self.valid().items() if k != "family"}))
        self.assertFalse(sd.custom_ok({k: v for k, v in self.valid().items() if k != "kind"}))

    def test_the_custom_list_keeps_only_valid_custom_entries_and_survives_a_round_trip(self):
        sd = self.sd
        a = self.valid()
        saved = list(sd.PRESETS)
        self.addCleanup(lambda: sd.PRESETS.__setitem__(slice(None), saved))
        broken = {**copy.deepcopy(a), "id": "broken-one", "kind": "audio"}
        builtin = next(p for p in saved if not p.get("custom"))
        sd.PRESETS[:] = [builtin, a, broken]
        sd.save_custom()
        self.assertEqual([p["id"] for p in json.loads(sd.CUSTOM_FILE.read_text(encoding="utf-8"))], [a["id"]])
        self.assertTrue(sd.CUSTOM_FILE.read_text(encoding="utf-8").endswith("\n"))
        self.assertEqual(os.listdir(sd.SD_DIR).count("custom.json"), 1)
        self.assertFalse([n for n in os.listdir(sd.SD_DIR) if n.endswith(".tmp")])
        sd.PRESETS[:] = [builtin]
        sd.load_custom()
        self.assertEqual([p["id"] for p in sd.PRESETS], [builtin["id"], a["id"]])
        sd.load_custom()  # loading twice must not duplicate
        self.assertEqual(len(sd.PRESETS), 2)

    def test_load_custom_ignores_a_missing_file_a_broken_file_and_a_clash_with_a_built_in(self):
        sd = self.sd
        saved = list(sd.PRESETS)
        self.addCleanup(lambda: sd.PRESETS.__setitem__(slice(None), saved))
        builtin = next(p for p in saved if not p.get("custom"))
        clash = {**self.valid(), "id": builtin["id"]}
        for content in (None, "{not json", json.dumps({"a": 1}), json.dumps("text"), json.dumps([clash, 5, {"id": "x"}])):
            with self.subTest(content=content):
                sd.PRESETS[:] = [builtin]
                if content is None:
                    sd.CUSTOM_FILE.unlink(missing_ok=True)
                else:
                    sd.CUSTOM_FILE.write_text(content, encoding="utf-8")
                sd.load_custom()
                self.assertEqual(sd.PRESETS, [builtin])
        sd.CUSTOM_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
