"""The quantization list of a Hugging Face repo: one entry per language-model quant, without vision projectors and drafters.
Run: python -m unittest discover -s tests"""
import asyncio
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HAVE = all(importlib.util.find_spec(m) for m in ("fastapi", "httpx"))

AGENT = Path(__file__).resolve().parents[1] / "agent"
GB = 1000 ** 3


def load_models():
    # models.py reads its folders from the environment when it is imported; point them at a scratch folder
    os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())
    spec = importlib.util.spec_from_file_location("models_under_test", AGENT / "models.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["models_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def files(*pairs):
    return [{"path": p, "size": int(g * GB)} for p, g in pairs]


@unittest.skipUnless(HAVE, "fastapi and httpx are not installed")
class QuantListTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = load_models()

    def tags(self, repo_files):
        return [g["tag"] for g in self.models.group_quants(repo_files)]

    def test_a_repo_with_a_projector_and_a_drafter_lists_only_the_model_quants(self):
        # the file names of prism-ml/Bonsai-27B-gguf: a download of "Q8_0" or "BF16" there is a projector or a drafter, which llama.cpp does not load as a model
        repo = files(("Bonsai-27B-Q1_0.gguf", 3.8), ("Bonsai-27B-F16.gguf", 53.8), ("Bonsai-27B-dspark-bf16.gguf", 7.29), ("Bonsai-27B-dspark-Q4_1.gguf", 1.79),
                     ("Bonsai-27B-mmproj-BF16.gguf", 0.93), ("Bonsai-27B-mmproj-Q8_0.gguf", 0.63))
        self.assertEqual(self.tags(repo), ["Q1_0", "F16"])

    def test_the_old_prefix_form_and_folders_still_work(self):
        repo = files(("mmproj-F16.gguf", 0.9), ("gemma-3-4b-it-Q4_K_M.gguf", 2.5), ("gemma-3-4b-it-Q8_0.gguf", 4.1), ("sub/mmproj-model-f16.gguf", 0.9))
        self.assertEqual(self.tags(repo), ["Q4_K_M", "Q8_0"])

    def test_split_files_are_summed(self):
        repo = files(("Model-Q4_K_M-00001-of-00002.gguf", 10), ("Model-Q4_K_M-00002-of-00002.gguf", 4), ("Model-Q2_K.gguf", 5))
        groups = self.models.group_quants(repo)
        self.assertEqual([(g["tag"], g["size"]) for g in groups], [("Q2_K", 5 * GB), ("Q4_K_M", 14 * GB)])
        self.assertEqual(len(groups[1]["files"]), 2)

    def test_a_draft_model_next_to_the_main_one_is_not_a_quant_of_it(self):
        repo = files(("Qwen3-32B-Q4_K_M.gguf", 19), ("Qwen3-0.6B-Draft-Q8_0.gguf", 0.6))
        self.assertEqual(self.tags(repo), ["Q4_K_M"])

    def test_dflash2_drafters_are_not_quants_whatever_their_case_or_folder(self):
        # Ternary-Bonsai-2-9B-gguf: a download of "Q8_0" there is the drafter, which fails with "dflash requires ctx_other"
        repo = files(("Ternary-Bonsai-2-9B-Q2_0.gguf", 2.7), ("Ternary-Bonsai-2-9B-DFlash2-Q8_0.gguf", 1.2))
        self.assertEqual(self.tags(repo), ["Q2_0"])
        # GLM-5.3-Flash-Maya-GGUF: the only "Q4_K_M" is the drafter, which has no tokenizer
        self.assertEqual(self.tags(files(("DFlash2/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf", 3))), [])
        self.assertEqual(self.tags(files(("DFlash2/anything-Q4_K_M.gguf", 3), ("m-Q8_0.gguf", 4))), ["Q8_0"])

    def test_eagle_mtp_and_imatrix_files_are_not_quants(self):
        repo = files(("m-Q4_K_M.gguf", 4), ("m-eagle3-Q4_K_M.gguf", 1), ("m-mtp-Q8_0.gguf", 1), ("m.imatrix.gguf", 1))
        self.assertEqual(self.tags(repo), ["Q4_K_M"])

    def test_lora_adapters_are_not_quants(self):
        # harness-hub/Qwen3.8-27B-super-adapter-GGUF: the "F16" there is a LoRA adapter, not a model
        self.assertEqual(self.tags(files(("Qwen3.8-27B-super-adapter-lora-F16.gguf", 0.5))), [])
        repo = files(("m-Q4_K_M.gguf", 4), ("m-LoRA-F16.gguf", 0.1), ("loras/style.Q8_0.gguf", 0.1), ("m-lora_Q8_0.gguf", 0.1), ("m-adapter-F32.gguf", 0.1))
        self.assertEqual(self.tags(repo), ["Q4_K_M"])

    def test_a_model_whose_name_only_contains_lora_inside_a_word_is_kept(self):
        self.assertEqual(self.tags(files(("Flora-7B-Q4_K_M.gguf", 4), ("Dolorabot-Q8_0.gguf", 7))), ["Q4_K_M", "Q8_0"])

    def test_a_repo_with_nothing_but_a_projector_has_no_quants(self):
        self.assertEqual(self.tags(files(("mmproj-BF16.gguf", 1))), [])


@unittest.skipUnless(HAVE, "fastapi and httpx are not installed")
class MachineTests(unittest.TestCase):
    """What the Settings panel and the fit verdicts take as the GPU memory a model can use."""

    @classmethod
    def setUpClass(cls):
        cls.models = load_models()

    def machine(self, gpu, loaded=False):
        async def list_models():
            return [{"status": "loaded" if loaded else "unloaded"}]
        with mock.patch.object(self.models, "_hardware_sync", return_value={"gpu": gpu}), mock.patch.object(self.models, "list_models", list_models):
            return asyncio.run(self.models.machine())

    def test_an_idle_gpu_counts_what_other_apps_use_and_keeps_a_1024_mb_margin(self):
        hw = self.machine({"total_mb": 8000, "used_mb": 1500})
        self.assertEqual((hw["others_mb"], hw["usable_mb"]), (1500, 8000 - 1500 - 1024))

    def test_while_a_model_is_loaded_other_apps_are_assumed_to_use_the_reserve(self):
        hw = self.machine({"total_mb": 8000, "used_mb": 7000}, loaded=True)  # the model's own memory is in used_mb
        self.assertEqual((hw["others_mb"], hw["usable_mb"]), (self.models.VRAM_RESERVE_MB, 8000 - self.models.VRAM_RESERVE_MB - 1024))

    def test_nothing_is_usable_when_the_margin_does_not_fit(self):
        self.assertEqual(self.machine({"total_mb": 1000, "used_mb": 900})["usable_mb"], 0)

    def test_without_a_gpu_there_is_no_usable_memory(self):
        self.assertNotIn("usable_mb", self.machine(None))


if __name__ == "__main__":
    unittest.main()
