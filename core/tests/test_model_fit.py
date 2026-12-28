"""The parts of models.py that decide whether a model fits: the GGUF header reader, the architecture numbers, the fit verdicts, and the router's progress events.
Run: python -m unittest discover -s tests"""
import asyncio
import struct
import types
import unittest
from unittest import mock

from test_model_quants import HAVE, load_models

MB = 1024 * 1024


def s(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def kv(key, vtype, payload):
    return s(key) + struct.pack("<I", vtype) + payload


def u32(key, v):
    return kv(key, 4, struct.pack("<I", v))


def text(key, v):
    return kv(key, 8, s(v))


def array(key, etype, items):
    return kv(key, 9, struct.pack("<IQ", etype, len(items)) + b"".join(items))


def gguf(*entries, count=None):
    return b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(entries) if count is None else count) + b"".join(entries)


@unittest.skipUnless(HAVE, "needs fastapi and httpx")
class GgufHeaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_models()

    def test_reads_the_architecture_and_number_keys(self):
        meta = self.m.parse_gguf(gguf(text("general.architecture", "llama"), u32("llama.block_count", 32), text("general.name", "Tiny")))
        self.assertEqual(meta, {"general.architecture": "llama", "llama.block_count": 32, "general.name": "Tiny"})

    def test_refuses_a_file_that_is_not_gguf(self):
        with self.assertRaisesRegex(ValueError, "not a GGUF file"):
            self.m.parse_gguf(b"GGML" + bytes(40))

    def test_a_header_that_ends_early_asks_for_more_bytes(self):
        full = gguf(text("general.architecture", "llama"), u32("llama.block_count", 32))
        for cut in (3, 10, 25, len(full) - 1):  # inside the magic, the counts, a key, the last value
            with self.subTest(cut=cut), self.assertRaises(self.m.NeedMore):
                self.m.parse_gguf(full[:cut])

    def test_every_fixed_size_type_is_decoded(self):
        cases = {0: ("<B", 200), 1: ("<b", -5), 2: ("<H", 60000), 3: ("<h", -300), 4: ("<I", 4000000000), 5: ("<i", -70000),
                 6: ("<f", 1.5), 7: ("<?", True), 10: ("<Q", 2 ** 40), 11: ("<q", -2 ** 40), 12: ("<d", 0.25)}
        for t, (code, v) in cases.items():
            with self.subTest(type=t):
                meta = self.m.parse_gguf(gguf(kv("x.value", t, struct.pack(code, v))))
                self.assertEqual(meta["x.value"], v)

    def test_an_unsupported_type_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "unsupported GGUF value type 99"):
            self.m.parse_gguf(gguf(kv("x.value", 99, b"")))

    def test_small_arrays_are_kept_and_a_per_layer_list_stays_a_list(self):
        meta = self.m.parse_gguf(gguf(array("llama.attention.head_count_kv", 4, [struct.pack("<I", n) for n in (8, 8, 0, 4)])))
        self.assertEqual(meta["llama.attention.head_count_kv"], [8, 8, 0, 4])

    def test_big_arrays_are_skipped_and_the_next_key_is_still_read(self):
        numbers = kv("x.big", 9, struct.pack("<IQ", 4, 5000) + bytes(4 * 5000))  # more than 4096 elements
        strings = kv("x.names", 9, struct.pack("<IQ", 8, 5000) + b"".join(s("ab") for _ in range(5000)))
        meta = self.m.parse_gguf(gguf(numbers, strings, u32("x.after", 7)))
        self.assertEqual(meta, {"x.big": None, "x.names": None, "x.after": 7})

    def test_an_array_of_4096_is_still_read(self):
        meta = self.m.parse_gguf(gguf(kv("x.edge", 9, struct.pack("<IQ", 0, 4096) + bytes(4096))))
        self.assertEqual(len(meta["x.edge"]), 4096)

    def test_arrays_just_over_the_limit_are_skipped(self):
        meta = self.m.parse_gguf(gguf(kv("x.edge", 9, struct.pack("<IQ", 0, 4097) + bytes(4097)), u32("x.after", 7)))
        self.assertEqual(meta, {"x.edge": None, "x.after": 7})

    def test_a_small_array_of_strings_is_kept(self):
        meta = self.m.parse_gguf(gguf(array("x.names", 8, [s("ab"), s("")]), u32("x.after", 7)))
        self.assertEqual(meta, {"x.names": ["ab", ""], "x.after": 7})

    def test_skipping_may_end_exactly_at_the_end_of_the_buffer_but_not_past_it(self):
        skipped = {"long string": text("x.long", "a" * 513),
                   "numbers": kv("x.big", 9, struct.pack("<IQ", 0, 5000) + bytes(5000)),
                   "strings": kv("x.names", 9, struct.pack("<IQ", 8, 5000) + b"".join(s("") for _ in range(5000)))}
        for name, entry in skipped.items():
            with self.subTest(name):
                data = gguf(entry)
                self.assertEqual(list(self.m.parse_gguf(data).values()), [None])  # the entry ends exactly where the buffer ends
                for cut in (1, 4, 7, 8, 9):  # a truncation inside the skipped part, inside a length prefix, or right after one
                    with self.assertRaises(self.m.NeedMore, msg=f"cut {cut}"):
                        self.m.parse_gguf(data[:-cut])

    def test_a_long_string_is_skipped(self):
        meta = self.m.parse_gguf(gguf(text("x.long", "a" * 513), text("x.short", "a" * 512), u32("x.after", 7)))
        self.assertEqual(meta, {"x.long": None, "x.short": "a" * 512, "x.after": 7})

    def test_tokenizer_keys_are_not_kept_but_still_skipped_correctly(self):
        meta = self.m.parse_gguf(gguf(text("tokenizer.model", "gpt2"), u32("tokenizer.eos", 5), text("general.architecture", "llama")))
        self.assertEqual(meta, {"tokenizer.model": None, "tokenizer.eos": None, "general.architecture": "llama"})

    def test_it_stops_at_the_tokenizer_once_the_architecture_keys_are_read(self):
        head = (text("general.architecture", "llama") + u32("llama.attention.head_count", 32))
        data = b"GGUF" + struct.pack("<IQQ", 3, 0, 5) + head + s("tokenizer.ggml.tokens") + struct.pack("<I", 9)  # nothing valid follows
        meta = self.m.parse_gguf(data)
        self.assertEqual(set(meta), {"general.architecture", "llama.attention.head_count"})

    def test_it_keeps_reading_tokenizer_keys_until_the_head_count_is_known(self):
        with self.assertRaises(self.m.NeedMore):  # no head_count yet, so the cut-off must not apply
            self.m.parse_gguf(b"GGUF" + struct.pack("<IQQ", 3, 0, 3) + text("general.architecture", "llama") + s("tokenizer.model") + struct.pack("<I", 8))


@unittest.skipUnless(HAVE, "needs fastapi and httpx")
class ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_models()

    def info(self, **keys):
        meta = {"general.architecture": "llama", "general.name": "Tiny"}
        meta.update({f"llama.{k}": v for k, v in keys.items()})
        return self.m.arch_info(meta)

    def test_a_gguf_without_an_architecture_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no architecture"):
            self.m.arch_info({"general.name": "x"})

    def test_key_and_value_sizes_come_from_the_embedding_and_the_head_count(self):
        a = self.info(block_count=32, embedding_length=4096, **{"attention.head_count": 32, "attention.head_count_kv": 8, "context_length": 8192})
        self.assertEqual((a["arch"], a["name"], a["layers"], a["ctx_train"]), ("llama", "Tiny", 32, 8192))
        self.assertEqual(a["kv_elems"], 8 * 32 * (128 + 128))
        self.assertFalse(a["swa"])
        self.assertIsNone(a["experts"])

    def test_without_a_kv_head_count_every_head_has_its_own_cache(self):
        a = self.info(block_count=2, embedding_length=64, **{"attention.head_count": 4})
        self.assertEqual(a["kv_elems"], 4 * 2 * (16 + 16))

    def test_explicit_key_and_value_lengths_win(self):
        a = self.info(block_count=2, embedding_length=64, **{"attention.head_count": 4, "attention.head_count_kv": 1,
                                                              "attention.key_length": 10, "attention.value_length": 20})
        self.assertEqual(a["kv_elems"], 2 * 1 * 30)

    def test_a_per_layer_list_of_kv_heads_is_summed(self):
        a = self.info(block_count=3, embedding_length=60, **{"attention.head_count": 6, "attention.head_count_kv": [1, 2, 0]})
        self.assertEqual(a["kv_elems"], 3 * (10 + 10))

    def test_the_cache_size_is_unknown_when_a_number_is_missing(self):
        self.assertIsNone(self.info(embedding_length=64, **{"attention.head_count": 4})["kv_elems"])  # no layer count
        self.assertIsNone(self.info(block_count=2, **{"attention.head_count": 4})["kv_elems"])  # no embedding length, so no key length
        self.assertIsNone(self.info(block_count=2, embedding_length=64)["kv_elems"])  # no head count

    def test_a_sliding_window_and_the_expert_count_are_reported(self):
        a = self.info(**{"attention.sliding_window": 4096, "expert_count": 8})
        self.assertTrue(a["swa"])
        self.assertEqual(a["experts"], 8)

    def test_qwen4_counts_only_the_sparse_attention_layers_and_their_indexer_keys(self):
        keys = {"block_count": 9, "embedding_length": 2048, "attention.head_count": 16, "attention.head_count_kv": 2, "attention.key_length": 256,
                "attention.value_length": 256, "attention.indexer.key_length": 128, "attention.compress_ratios": [0, 0, 0, 4, 0, 0, 0, 4, 4],
                "nextn_predict_layers": 1}  # the 9th layer is the MTP block
        def info(arch):
            return self.m.arch_info({"general.architecture": arch, **{f"{arch}.{k}": v for k, v in keys.items()}})
        self.assertEqual(info("qwen4exp")["kv_elems"], 2 * (2 * (256 + 256) + 2 * 128))
        self.assertEqual(info("deepseek4")["kv_elems"], 9 * 2 * (256 + 256))  # compress ratios mean something else elsewhere

    def test_kv_size_per_token_follows_the_cache_type(self):
        m = self.m
        self.assertIsNone(m.kv_mb_per_token(None))
        self.assertIsNone(m.kv_mb_per_token({}))
        self.assertIsNone(m.kv_mb_per_token({"kv_elems": 0}))
        arch = {"kv_elems": MB}
        for kind, bytes_per_element in (("f16", 2.0), ("q8_0", 34 / 32), ("q4_0", 18 / 32), ("not-a-type", 2.0)):
            m.KV_TYPE = kind
            self.assertAlmostEqual(m.kv_mb_per_token(arch), bytes_per_element, msg=kind)
        m.KV_TYPE = "q8_0"


@unittest.skipUnless(HAVE, "needs fastapi and httpx")
class FitVerdictTests(unittest.TestCase):
    """assess(): weights 1000 MB, overhead 300 + max(256, 6%) = 556 MB, so a model without a known cache needs 1556 MB."""

    @classmethod
    def setUpClass(cls):
        cls.m = load_models()

    def setUp(self):
        self.m.KV_TYPE = "f16"
        self.addCleanup(setattr, self.m, "KV_TYPE", "q8_0")

    def fit(self, usable, ram=0, size=1000, arch=None, **kw):
        hw = {"gpu": {"total_mb": 8000, "used_mb": 0}, "usable_mb": usable, "ram_avail_mb": 1536 + ram}
        return self.m.assess(size * MB, arch, hw, **kw)

    def test_the_numbers_of_a_model_with_an_unknown_cache(self):
        r = self.fit(5000)
        self.assertEqual((r["weights_mb"], r["kv_mb"], r["overhead_mb"], r["need_mb"]), (1000, 0, 556, 1556))
        self.assertFalse(r["kv_known"])
        self.assertFalse(r["kv_upper_bound"])
        self.assertNotIn("max_ctx", r)

    def test_the_overhead_grows_with_big_weights(self):
        r = self.fit(50000, size=10000)  # 6% of 10000 = 600 > 256
        self.assertEqual((r["overhead_mb"], r["need_mb"]), (900, 10900))

    def test_without_a_readable_gpu_the_verdict_is_unknown(self):
        r = self.m.assess(1000 * MB, None, {"gpu": None})
        self.assertEqual(r["verdict"], "unknown")
        self.assertIn("GPU_VRAM_MB", r["reason"])
        self.assertEqual(r["need_mb"], 1556)

    def test_verdict_edges(self):
        cases = [(1729, 0, "fits"), (1728, 0, "tight"), (1556, 0, "tight"), (1555, 1, "offload"), (1555, 0, "no"), (1000, 556, "offload"), (1000, 555, "no")]
        for usable, ram, verdict in cases:
            with self.subTest(usable=usable, ram=ram):
                self.assertEqual(self.fit(usable, ram)["verdict"], verdict)

    def test_a_model_needing_exactly_90_percent_of_the_usable_memory_still_fits(self):
        self.assertEqual(self.fit(1800, size=1064)["verdict"], "fits")  # need 1620 = 0.9 * 1800
        self.assertEqual(self.fit(1799, size=1064)["verdict"], "tight")

    def test_the_gigabytes_in_the_reasons_are_rounded_to_a_tenth(self):
        need = 10900  # 10000 MB of weights + 900 MB overhead
        for short, gb in ((2611, "2.5"), (2612, "2.6")):
            with self.subTest(short=short):
                self.assertIn(f"about {gb} GB of RAM", self.fit(need - short, ram=short, size=10000)["reason"])
                self.assertIn(f"short by about {gb} GB", self.fit(need - short, ram=0, size=10000)["reason"])
                self.assertIn(f"about {gb} GB", self.fit(50000, ram=short - 1, cpu_mb=short, size=10000)["reason"])

    def test_the_reasons_say_what_to_do(self):
        self.assertIn("room to spare", self.fit(5000)["reason"])
        self.assertIn("little headroom", self.fit(1600)["reason"])
        offload = self.fit(1000, ram=2048 + 556)  # short by 556 MB of VRAM
        self.assertEqual(offload["ram_needed_mb"], 556)
        self.assertIn("about 0.5 GB of RAM", offload["reason"])
        no = self.fit(1000, ram=0)
        self.assertNotIn("ram_needed_mb", no)
        self.assertIn("short by about 0.5 GB", no["reason"])
        self.assertIn("smaller quant", no["reason"])

    def test_the_ram_still_missing_is_what_the_no_reason_reports(self):
        r = self.fit(8289, ram=1000, size=10000)  # 2611 MB short of VRAM, 1000 MB of RAM free
        self.assertEqual(r["verdict"], "no")
        self.assertIn("short by about 1.6 GB", r["reason"])

    def test_the_cache_for_the_context_is_added_and_the_longest_context_is_reported(self):
        arch = {"kv_elems": MB, "ctx_train": 4096}  # 2 MB per token at f16
        r = self.fit(3000, arch=arch, ctx=100)
        self.assertEqual((r["kv_mb"], r["need_mb"], r["max_ctx"]), (200, 1756, (3000 - 1000 - 556) // 2))
        self.assertTrue(r["kv_known"])

    def test_the_longest_context_is_capped_by_the_training_context_and_never_negative(self):
        arch = {"kv_elems": MB, "ctx_train": 500}
        self.assertEqual(self.fit(3000, arch=arch, ctx=10)["max_ctx"], 500)
        self.assertEqual(self.fit(500, arch=arch, ctx=10)["max_ctx"], 0)
        self.assertEqual(self.fit(3000, arch={"kv_elems": MB}, ctx=10)["max_ctx"], 722)  # no training context known

    def test_a_sliding_window_makes_the_cache_an_upper_bound(self):
        self.assertTrue(self.fit(5000, arch={"kv_elems": MB, "swa": True})["kv_upper_bound"])
        self.assertFalse(self.fit(5000, arch={"kv_elems": MB, "swa": False})["kv_upper_bound"])
        self.assertFalse(self.fit(5000, arch={"kv_elems": MB})["kv_upper_bound"])

    def test_extra_gpu_memory_counts_as_needed(self):
        self.assertEqual(self.fit(5000, extra_mb=500)["need_mb"], 2056)
        self.assertEqual(self.fit(2100, extra_mb=500)["verdict"], "tight")

    def test_parts_kept_on_the_cpu_must_fit_in_ram_whatever_the_gpu_says(self):
        self.assertEqual(self.fit(50000, ram=2000, cpu_mb=2000)["verdict"], "fits")
        r = self.fit(50000, ram=2000, cpu_mb=2001)
        self.assertEqual(r["verdict"], "no")
        self.assertIn("about 2.0 GB", r["reason"])
        self.assertIn("kept on the CPU", r["reason"])
        self.assertEqual(self.fit(50000, ram=-1000, cpu_mb=1)["verdict"], "no")  # less RAM than the OS reserve

    def test_cpu_parts_reduce_the_ram_left_for_offloading(self):
        self.assertEqual(self.fit(1000, ram=656, cpu_mb=100)["verdict"], "offload")  # 556 short, 656 - 100 free
        self.assertEqual(self.fit(1000, ram=655, cpu_mb=100)["verdict"], "no")


@unittest.skipUnless(HAVE, "needs fastapi and httpx")
class HardwareProbeTests(unittest.TestCase):
    """_hardware_sync() reads nvidia-smi and /proc/meminfo; machine() adds whether a model is loaded."""

    @classmethod
    def setUpClass(cls):
        cls.m = load_models()

    def probe(self, smi=None, meminfo="", manual=None):
        smi = self.smi("", 1) if smi is None else smi
        run = mock.Mock(side_effect=smi) if isinstance(smi, BaseException) else mock.Mock(return_value=smi)
        read = mock.Mock(side_effect=meminfo) if isinstance(meminfo, BaseException) else mock.Mock(return_value=meminfo)
        with mock.patch.object(self.m.subprocess, "run", run), mock.patch.dict(self.m.os.environ), \
                mock.patch.object(self.m.Path, "read_text", read), mock.patch.object(self.m, "free_disk_mb", return_value=123):
            self.m.os.environ.pop("GPU_VRAM_MB", None)
            if manual is not None:
                self.m.os.environ["GPU_VRAM_MB"] = manual
            return self.m._hardware_sync()

    @staticmethod
    def smi(out, code=0):
        return types.SimpleNamespace(returncode=code, stdout=out, stderr="")

    def test_one_gpu(self):
        hw = self.probe(self.smi("NVIDIA GeForce RTX 5050 Laptop GPU, 8151, 1500\n"))
        self.assertEqual(hw["gpu"], {"name": "NVIDIA GeForce RTX 5050 Laptop GPU", "total_mb": 8151, "used_mb": 1500})
        self.assertEqual(hw["disk_free_mb"], 123)

    def test_several_gpus_are_added_up(self):
        hw = self.probe(self.smi("A, 8000, 1000\n\nB, 4000, 500\n"))
        self.assertEqual(hw["gpu"], {"name": "A + B", "total_mb": 12000, "used_mb": 1500})

    def test_the_manual_vram_is_used_only_when_nvidia_smi_gives_nothing(self):
        self.assertEqual(self.probe(self.smi("A, 8000, 1000"), manual="4000")["gpu"]["total_mb"], 8000)
        for smi in (OSError("no nvidia-smi"), self.m.subprocess.TimeoutExpired("nvidia-smi", 5), self.smi("", 0), self.smi("A, 8000, 1000", 9), self.smi("garbage")):
            with self.subTest(smi=smi):
                hw = self.probe(smi, manual=" 4000 ")
                self.assertEqual(hw["gpu"], {"name": "manual (GPU_VRAM_MB)", "total_mb": 4000, "used_mb": self.m.VRAM_RESERVE_MB})
                self.assertIsNone(self.probe(smi, manual="lots")["gpu"])
                self.assertIsNone(self.probe(smi)["gpu"])

    def test_nvidia_smi_is_run_without_a_shell_and_with_a_timeout(self):
        run = mock.Mock(return_value=self.smi("A, 8000, 1000"))
        with mock.patch.object(self.m.subprocess, "run", run), mock.patch.object(self.m, "free_disk_mb", return_value=1):
            self.m._hardware_sync()
        args, kw = run.call_args
        self.assertEqual(args[0][0], "nvidia-smi")
        self.assertEqual(kw["timeout"], 5)
        self.assertFalse(kw.get("shell", False))
        self.assertIs(kw["capture_output"], True)
        self.assertIs(kw["text"], True)
        self.assertIs(kw["check"], False)  # a failing nvidia-smi is read from its return code, not raised

    def test_the_free_disk_is_the_smaller_of_the_two_folders_in_mb(self):
        free = {"/": 50 * MB * 1024, str(self.m.SETTINGS.parent): 20 * MB * 1024}
        with mock.patch.object(self.m.shutil, "disk_usage", lambda path: mock.Mock(free=free[str(path)])):
            self.assertEqual(self.m.free_disk_mb(), 20 * 1024)
        with mock.patch.object(self.m.shutil, "disk_usage", lambda path: mock.Mock(free=7 * MB + 5) if str(path) == "/" else (_ for _ in ()).throw(OSError())):
            self.assertEqual(self.m.free_disk_mb(), 7)  # a folder that cannot be measured is left out
        with mock.patch.object(self.m.shutil, "disk_usage", side_effect=OSError):
            self.assertEqual(self.m.free_disk_mb(), 0)

    def test_memory_is_read_from_proc_meminfo_in_mb(self):
        hw = self.probe(meminfo="MemTotal:       8192000 kB\nMemFree: 1 kB\nMemAvailable:   4096000 kB\n")
        self.assertEqual((hw["ram_total_mb"], hw["ram_avail_mb"]), (8000, 4000))

    def test_memory_that_cannot_be_read_is_zero(self):
        self.assertEqual(self.probe(meminfo=OSError())["ram_total_mb"], 0)
        hw = self.probe(meminfo="MemTotal: 8192000 kB\nMemAvailable: lots\n")  # what was read before the bad line stays
        self.assertEqual((hw["ram_total_mb"], hw["ram_avail_mb"]), (8000, 0))
        hw = self.probe(meminfo="MemTotal: 2048 kB\n")
        self.assertEqual((hw["ram_total_mb"], hw["ram_avail_mb"]), (2, 0))

    def test_a_router_that_cannot_be_asked_counts_as_no_model_loaded(self):
        async def broken():
            raise self.m.HTTPException(503, "llama is not ready")
        with mock.patch.object(self.m, "_hardware_sync", return_value={"gpu": {"total_mb": 8000, "used_mb": 1500}}), mock.patch.object(self.m, "list_models", broken):
            hw = asyncio.run(self.m.machine())
        self.assertFalse(hw["model_loaded"])
        self.assertEqual(hw["others_mb"], 1500)

    def machine(self, status, avail, total=11837):
        async def listed():
            return [{"id": "m", "status": status}]
        read = {"gpu": None, "ram_total_mb": total, "ram_avail_mb": avail}
        with mock.patch.object(self.m, "_hardware_sync", return_value=read), mock.patch.object(self.m, "list_models", listed):
            return asyncio.run(self.m.machine())

    def test_the_ram_of_a_loaded_model_counts_as_free_for_the_next_one(self):
        others = self.m.RAM_OTHERS_MB
        for status, avail, total, free in (("loaded", 2113, 11837, 11837 - others), ("loading", 2113, 11837, 11837 - others),
                                           ("loaded", 11000, 11837, 11000), ("unloaded", 2113, 11837, 2113), ("loaded", 0, 0, 0)):
            with self.subTest(status=status, avail=avail, total=total):
                hw = self.machine(status, avail, total)
                self.assertEqual((hw["ram_free_mb"], hw["ram_avail_mb"]), (free, avail))  # what the panel shows stays measured

    def test_the_chat_fit_check_offloads_into_the_ram_a_loaded_model_will_give_back(self):
        hw = {**self.machine("loaded", 2113), "gpu": {"total_mb": 8151}, "usable_mb": 5079}
        gib = 1024 * MB
        self.assertEqual(self.m.assess(8 * gib, None, hw)["verdict"], "offload")
        self.assertEqual(self.m.assess(8 * gib, None, {**hw, "ram_free_mb": 2113})["verdict"], "no")
        self.assertEqual(self.m.assess(gib, None, hw, cpu_mb=4096)["verdict"], "fits")  # CPU parts fit in that RAM too


@unittest.skipUnless(HAVE, "needs fastapi and httpx")
class RouterEventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_models()

    def setUp(self):
        self.m.LIVE.clear()
        self.addCleanup(self.m.LIVE.clear)

    def test_lines_of_the_event_stream(self):
        p = self.m.parse_event
        self.assertEqual(p('data: {"a": 1}'), {"a": 1})
        self.assertEqual(p('  data:{"a": 1}  '), {"a": 1})
        self.assertEqual(p('{"a": 1}'), {"a": 1})
        for line in ("", "data:", "event: model_status", ": keep-alive", "data: {broken", "{broken", "data: [1]"):
            with self.subTest(line=line):
                self.assertIsNone(p(line))

    def test_download_progress_adds_up_the_files(self):
        self.m.apply_event({"model": "m", "event": "download_progress",
                            "data": {"a.gguf": {"done": 5, "total": 10}, "b.gguf": {"done": 1, "total": 2}, "note": 7, "c": {}}})
        self.assertEqual(self.m.LIVE["m"], {"state": "downloading", "done": 6, "total": 12})

    def test_progress_without_data_counts_zero(self):
        self.m.apply_event({"model": "m", "event": "download_progress", "data": [1, 2]})
        self.assertEqual(self.m.LIVE["m"], {"state": "downloading", "done": 0, "total": 0})

    def test_a_failed_download_keeps_a_short_message(self):
        a = self.m.apply_event
        a({"model": "m", "event": "download_failed", "data": {"message": "disk full"}})
        self.assertEqual(self.m.LIVE["m"], {"state": "failed", "message": "disk full"})
        a({"model": "m", "event": "download_failed", "data": {}})
        self.assertEqual(self.m.LIVE["m"]["message"], "download failed")
        a({"model": "m", "event": "download_failed", "data": {"code": 3}})
        self.assertEqual(self.m.LIVE["m"]["message"], "{'code': 3}")
        a({"model": "m", "event": "download_failed", "data": {"message": "x" * 300}})
        self.assertEqual(self.m.LIVE["m"]["message"], "x" * 200)

    def test_a_cancelled_download_is_not_a_failed_one(self):
        self.m.LIVE["m"] = {"state": "downloading"}
        self.m.apply_event({"model": "m", "event": "download_failed", "data": {"stopped": True}})
        self.assertNotIn("m", self.m.LIVE)

    def test_loading_shows_the_progress_value(self):
        a = self.m.apply_event
        a({"model": "m", "event": "model_status", "data": {"status": "loading", "progress": {"value": 0.5}}})
        self.assertEqual(self.m.LIVE["m"], {"state": "loading", "progress": 0.5})
        a({"model": "m", "event": "model_status", "data": {"status": "loading"}})
        self.assertEqual(self.m.LIVE["m"], {"state": "loading", "progress": None})

    def test_finished_loaded_and_removed_models_drop_their_live_state(self):
        for event, data in (("download_finished", {}), ("model_status", {"status": "loaded"}), ("model_remove", {})):
            with self.subTest(event=event):
                self.m.LIVE["m"] = {"state": "downloading"}
                self.m.apply_event({"model": "m", "event": event, "data": data})
                self.assertNotIn("m", self.m.LIVE)

    def test_other_events_and_other_models_are_left_alone(self):
        self.m.LIVE.update(m={"state": "downloading"}, other={"state": "loading"})
        self.m.apply_event({"model": "m", "event": "something_else", "data": {}})
        self.m.apply_event({"model": "m", "event": "download_finished"})  # no data at all
        self.assertEqual(set(self.m.LIVE), {"other"})


if __name__ == "__main__":
    unittest.main()
