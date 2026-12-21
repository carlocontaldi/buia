"""Tests for cogvideo/generate.py: what one job gives to the pipelines and to ffmpeg, and what it leaves behind.

torch, diffusers, numpy and imageio_ffmpeg are only in the cogvideo image, so small stand-ins take their place. The last line of
render (the pipeline's frames to uint8) is real array maths and is NOT checked here: it needs numpy.

Run from core:  python -m unittest discover -s tests
"""
import contextlib
import importlib.util
import io
import json
import runpy
import sys
import tempfile
import types
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock, patch

COGVIDEO = Path(__file__).resolve().parents[1] / "cogvideo"


def load(name):
    spec = importlib.util.spec_from_file_location(f"cogvideo_{name}_for_jobs", COGVIDEO / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generate = load("generate")
server = load("server")  # it checks requests and describes the results, so generate.py has to make the format it names

GOOD = "a" * 32
SHAPE = (server.FRAMES, server.HEIGHT, server.WIDTH, 3)


class Embedding:
    """Stands in for a tensor: remembers where .to() sent it."""

    def __init__(self, *history):
        self.history = history

    def to(self, where):
        return Embedding(*self.history, where)


class FakePipe:
    """A loaded pipeline. `log` is everything that happened, in order."""

    def __init__(self, log):
        self.log = log
        self.vae = types.SimpleNamespace(enable_tiling=partial(log.append, "tiling"), enable_slicing=partial(log.append, "slicing"))

    def enable_model_cpu_offload(self):
        self.log.append("model offload")

    def enable_sequential_cpu_offload(self):
        self.log.append("sequential offload")

    def encode_prompt(self, prompt, **kwargs):
        self.log.append(("encode", prompt, kwargs))
        return Embedding("pos"), Embedding("neg")

    def __call__(self, **kwargs):
        self.log.append(("generate", kwargs))
        for i in range(kwargs["num_inference_steps"]):
            self.log.append(f"step {i} ran")
            tensors = {"latents": i}
            kwargs["callback_on_step_end"](self, i, 1000 - i, tensors).pop("latents")  # diffusers reads them back from the answer
        return types.SimpleNamespace(frames=["the video"])


class FakeGenerator:
    def __init__(self, device):
        self.device, self.seed = device, None

    def manual_seed(self, seed):
        self.seed = seed
        return self


class LibraryCase(unittest.TestCase):
    """torch and diffusers stand-ins that write into self.log."""

    def setUp(self):
        self.log = []

        @contextlib.contextmanager
        def no_grad():
            self.log.append("no_grad on")
            yield
            self.log.append("no_grad off")

        def pipeline_class(kind):
            def from_pretrained(folder, **kwargs):
                self.log.append(("load", kind, folder, kwargs))
                return FakePipe(self.log)
            return types.SimpleNamespace(from_pretrained=from_pretrained)

        torch = types.SimpleNamespace(float16="float16", bfloat16="bfloat16", no_grad=no_grad, Generator=FakeGenerator,
                                      device=lambda name: f"device:{name}")
        diffusers = types.SimpleNamespace(CogVideoXPipeline=pipeline_class("text"), CogVideoXImageToVideoPipeline=pipeline_class("picture"))
        # numpy is an opaque mock: it only lets render() reach its end
        modules = patch.dict(sys.modules, {"torch": torch, "diffusers": diffusers, "numpy": MagicMock()})
        modules.start()
        self.addCleanup(modules.stop)

    def entry(self, kind):
        found = [e for e in self.log if isinstance(e, tuple) and e[0] == kind]
        self.assertEqual(len(found), 1, self.log)
        return found[0]


class EmbedTests(LibraryCase):
    def test_only_the_text_encoder_is_loaded_and_the_prompt_is_encoded_on_the_cpu(self):
        pos, neg = generate.embed("a fox", "blurry")
        self.assertEqual(self.entry("load")[1:], ("text", generate.MODEL, {"transformer": None, "vae": None, "dtype": "bfloat16"}))
        _, prompt, options = self.entry("encode")
        self.assertEqual(prompt, "a fox")
        self.assertEqual(options, {"negative_prompt": "blurry", "do_classifier_free_guidance": True, "num_videos_per_prompt": 1,
                                   "max_sequence_length": 226, "device": "cpu", "dtype": "bfloat16"})  # 226: see the README
        self.assertEqual(self.log[1:], ["no_grad on", self.entry("encode"), "no_grad off"])
        self.assertEqual((pos.history, neg.history), (("pos", "float16"), ("neg", "float16")))  # the 2b transformer is fp16

    def test_the_picture_model_gets_bf16_embeddings_from_its_own_folder(self):
        pos, neg = generate.embed("a fox", image=True)
        self.assertEqual(self.entry("load")[1:3], ("picture", generate.I2V_MODEL))
        self.assertEqual((pos.history, neg.history), (("pos", "bfloat16"), ("neg", "bfloat16")))

    def test_without_more_arguments_it_is_text_to_video_with_an_empty_negative_prompt(self):
        generate.embed("a fox")
        self.assertEqual(self.entry("load")[1], "text")
        self.assertEqual(self.entry("encode")[2]["negative_prompt"], "")


class RenderTests(LibraryCase):
    def render(self, steps=3, seed=7, **extra):
        with contextlib.redirect_stdout(io.StringIO()) as self.printed:
            return generate.render(Embedding("pos"), Embedding("neg"), steps, seed, **extra)

    def test_text_to_video_gives_the_pipeline_the_job_and_the_servers_format(self):
        self.render(device="cpu", guidance=4.5)
        self.assertEqual(self.entry("load")[1:], ("text", generate.MODEL, {"text_encoder": None, "tokenizer": None, "dtype": "float16"}))
        asked = dict(self.entry("generate")[1])
        self.assertEqual((asked.pop("prompt_embeds").history, asked.pop("negative_prompt_embeds").history),
                         (("pos", "device:cpu"), ("neg", "device:cpu")))
        generator = asked.pop("generator")
        self.assertEqual((generator.device, generator.seed), ("cpu", 7))
        del asked["callback_on_step_end"]
        self.assertEqual(asked, {"height": server.HEIGHT, "width": server.WIDTH, "num_frames": server.FRAMES, "num_inference_steps": 3,
                                 "guidance_scale": 4.5, "output_type": "np"})  # and no "image": that pipeline has no such argument

    def test_a_start_picture_goes_to_the_picture_model_in_bf16(self):
        picture = object()
        self.render(image=picture)
        self.assertEqual(self.entry("load")[1:], ("picture", generate.I2V_MODEL,
                                                  {"text_encoder": None, "tokenizer": None, "dtype": "bfloat16"}))
        self.assertIs(self.entry("generate")[1]["image"], picture)

    def test_by_default_it_runs_on_the_gpu_with_the_servers_guidance(self):
        self.render()
        asked = self.entry("generate")[1]
        self.assertEqual((asked["generator"].device, asked["prompt_embeds"].history), ("cuda", ("pos", "device:cuda")))
        self.assertEqual(asked["guidance_scale"], server.DEFAULT_GUIDANCE)

    def test_each_model_is_offloaded_its_own_way_and_only_on_the_gpu(self):
        for image, device, want in ((None, "cuda", ["model offload"]), ("picture", "cuda", ["sequential offload"]),
                                    (None, "cpu", []), ("picture", "cpu", [])):
            with self.subTest(image=image, device=device):
                self.log.clear()
                self.render(image=image, device=device)
                before = self.log[:self.log.index(self.entry("generate"))]
                self.assertEqual([e for e in before if isinstance(e, str) and e.endswith("offload")], want)
                self.assertIn("tiling", before)  # both keep the VAE's decode small
                self.assertIn("slicing", before)

    def test_the_phases_are_reported_as_they_happen(self):
        self.render(report=lambda *a: self.log.append(("report", *a)))
        happened = [e if isinstance(e, str) else e[1:] if e[0] == "report" else e[0] for e in self.log]
        self.assertEqual([e for e in happened if e not in ("model offload", "tiling", "slicing")], [
            ("loading",), "load", ("sampling", 0, 3), "generate",
            "step 0 ran", ("sampling", 1, 3), "step 1 ran", ("sampling", 2, 3), "step 2 ran", ("sampling", 3, 3), ("decoding",)])

    def test_every_step_is_printed_for_the_container_log(self):
        self.render()
        self.assertEqual(self.printed.getvalue(), "step 1/3\nstep 2/3\nstep 3/3\n")

    def test_the_converted_frames_are_handed_back(self):
        self.assertIsNotNone(self.render())  # what is in them needs numpy


class WriteWebmTests(unittest.TestCase):
    """ffmpeg is a small Python process here, started with the options write_webm chose (so `check` and `input` act for real)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.commands = []
        self.ffmpeg = "import sys; open(sys.argv[1], 'wb').write(sys.stdin.buffer.read())"
        real_run = generate.subprocess.run

        def run(cmd, **kwargs):
            self.commands.append(cmd)
            return real_run([sys.executable, "-c", self.ffmpeg, cmd[-1]], **kwargs)

        imageio_ffmpeg = types.SimpleNamespace(get_ffmpeg_exe=lambda: "the-ffmpeg-binary")
        for p in (patch.object(generate.tempfile, "gettempdir", return_value=tmp.name), patch.object(generate.subprocess, "run", run),
                  patch.dict(sys.modules, {"imageio_ffmpeg": imageio_ffmpeg})):
            p.start()
            self.addCleanup(p.stop)

    def frames(self, shape=SHAPE):
        return types.SimpleNamespace(shape=shape, tobytes=lambda: b"raw frames")

    def test_the_frames_become_the_output_file_in_the_servers_format(self):
        generate.write_webm(self.frames(), self.tmp / f"{GOOD}.webm")
        self.assertEqual((self.tmp / f"{GOOD}.webm").read_bytes(), b"raw frames")
        cmd = self.commands[0]
        self.assertEqual(cmd[0], "the-ffmpeg-binary")
        self.assertEqual((cmd[cmd.index("-s") + 1], cmd[cmd.index("-r") + 1]), (f"{server.WIDTH}x{server.HEIGHT}", str(server.FPS)))
        self.assertEqual([p.name for p in self.tmp.iterdir()], [f"{GOOD}.webm"])

    def test_a_failed_ffmpeg_fails_the_job_and_leaves_no_video(self):
        self.ffmpeg = "import sys; sys.stdin.buffer.read(); open(sys.argv[1], 'wb').write(b'half'); sys.exit(1)"
        with self.assertRaises(generate.subprocess.CalledProcessError):
            generate.write_webm(self.frames(), self.tmp / f"{GOOD}.webm")
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_only_a_generated_name_directly_in_the_temp_folder_is_written(self):
        (self.tmp / "sub").mkdir()
        bad = [self.tmp / name for name in ("video.webm", "a" * 31 + ".webm", "a" * 33 + ".webm", "A" * 32 + ".webm", GOOD + ".mp4")]
        for path in bad + [self.tmp / "sub" / f"{GOOD}.webm", self.tmp.parent / f"{GOOD}.webm"]:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "temporary directory"):
                generate.write_webm(self.frames(), path)
        self.assertEqual(self.commands, [])

    def test_frames_of_another_shape_are_refused_before_ffmpeg_runs(self):
        frames, height, width = server.FRAMES, server.HEIGHT, server.WIDTH
        for shape in ((frames, width, height, 3), (frames, height, width, 4), (frames, height, width), (height, width, 3)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, f"must be {width}x{height} RGB"):
                generate.write_webm(self.frames(shape), self.tmp / f"{GOOD}.webm")
        self.assertEqual(self.commands, [])


class LoadImageTests(unittest.TestCase):
    def test_characters_outside_base64_are_refused_not_dropped(self):
        picture = MagicMock(format="PNG", size=(server.WIDTH, server.HEIGHT))  # Pillow takes anything: only decoding can refuse
        picture.__enter__.return_value = picture
        pil = types.SimpleNamespace(Image=types.SimpleNamespace(open=lambda _f: picture), UnidentifiedImageError=OSError)
        with patch.dict(sys.modules, {"PIL": pil}):
            generate.load_image("aGVsbG8=")
            with self.assertRaisesRegex(ValueError, "could not be read"):
                generate.load_image("aGVs!!!!bG8=")  # dropping the "!!!!" would leave the same good text


class JobCase(unittest.TestCase):
    """A temp folder of its own, with both model folders in it."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.gpu = False
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: self.gpu))
        for p in (patch.object(tempfile, "gettempdir", return_value=tmp.name), patch.dict(sys.modules, {"torch": torch})):
            p.start()
            self.addCleanup(p.stop)
        self.out = self.tmp / f"{GOOD}.webm"


class RunTests(JobCase):
    def setUp(self):
        super().setUp()
        self.calls, self.progress = {}, []
        (self.tmp / "model").mkdir()
        (self.tmp / "model" / "model_index.json").write_text("{}", encoding="utf-8")

        def embed(*args):
            self.calls["embed"] = args
            self.seen()
            return "pos", "neg"

        def render(*args):
            self.calls["render"] = args
            args[6]("sampling", 2, 3)  # the callable run() gives render to report with
            self.seen()
            return "frames"

        def write_webm(frames, path):
            self.calls["write"] = (frames, path)
            self.seen()

        for name, fake in (("MODEL", self.tmp / "model"), ("embed", embed), ("render", render), ("write_webm", write_webm)):
            p = patch.object(generate, name, fake)
            p.start()
            self.addCleanup(p.stop)

    def seen(self):
        """What server.py would read from the progress file at this moment."""
        self.progress.append(json.loads(Path(f"{self.out}.progress").read_text(encoding="utf-8")))

    def job(self, **extra):
        return {"prompt": "waves", "steps": 3, "seed": 11, "out": str(self.out)} | extra

    def test_the_jobs_values_reach_both_stages_and_the_writer(self):
        generate.run(self.job(negative="blur", guidance=2.5), device="cpu")
        self.assertEqual(self.calls["embed"], ("waves", "blur", False))
        args = self.calls["render"]
        self.assertEqual(args[:6] + args[7:], ("pos", "neg", 3, 11, "cpu", 2.5, None))
        self.assertEqual(self.calls["write"], ("frames", Path(generate.generated(self.out.name))))

    def test_a_job_without_guidance_gets_the_servers_default(self):
        generate.run(self.job(), device="cpu")
        self.assertEqual(self.calls["render"][5], server.DEFAULT_GUIDANCE)

    def test_the_progress_file_follows_the_stages(self):
        generate.run(self.job(), device="cpu")
        self.assertEqual(self.progress, [{"phase": "text", "step": 0, "steps": 0}, {"phase": "sampling", "step": 2, "steps": 3},
                                         {"phase": "saving", "step": 0, "steps": 0}])

    def test_without_a_gpu_a_gpu_job_stops_before_any_model(self):
        for extra in ({}, {"device": "cuda"}):
            with self.subTest(extra=extra), self.assertRaisesRegex(RuntimeError, "no GPU visible"):
                generate.run(self.job(), **extra)
        self.assertEqual(self.calls, {})

    def test_with_a_gpu_the_job_runs(self):
        self.gpu = True
        generate.run(self.job())
        self.assertEqual(self.calls["render"][4], "cuda")

    def test_an_output_elsewhere_or_of_another_kind_is_refused_before_any_work(self):
        for out in (self.tmp / "sub" / f"{GOOD}.webm", self.tmp.parent / f"{GOOD}.webm", self.tmp / f"{GOOD}.json"):
            with self.subTest(out=out), self.assertRaisesRegex(ValueError, "job output"):
                generate.run(self.job(out=str(out)), device="cpu")
        self.assertEqual(self.calls, {})


class MainTests(JobCase):
    """`python generate.py <job.json>`, as server.py starts it."""

    def setUp(self):
        super().setUp()
        self.job_file = self.tmp / f"{GOOD}.json"
        self.error = self.tmp / f"{GOOD}.webm.error"
        self.job_file.write_text(json.dumps({"prompt": "x", "steps": 1, "seed": 1, "out": str(self.out)}), encoding="utf-8")

    def main(self):
        with patch.object(sys, "argv", ["generate.py", str(self.job_file)]), self.assertRaises(SystemExit) as stopped:
            runpy.run_path(str(COGVIDEO / "generate.py"), run_name="__main__")
        return stopped.exception.code

    def test_a_failed_job_leaves_its_reason_for_the_server_and_exits_with_1(self):
        self.assertEqual(self.main(), 1)  # no GPU in this test
        self.assertTrue(self.error.read_text(encoding="utf-8").startswith("RuntimeError: no GPU visible"))

    def test_a_long_reason_is_cut_to_its_first_500_characters(self):
        def broken():
            raise RuntimeError("x" * 1000)

        with patch.dict(sys.modules, {"torch": types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=broken))}):
            self.assertEqual(self.main(), 1)
        self.assertEqual(self.error.read_text(encoding="utf-8"), ("RuntimeError: " + "x" * 1000)[:500])

    def test_a_job_file_that_cannot_be_read_exits_with_1_and_writes_nothing(self):
        self.job_file.write_text("{not json", encoding="utf-8")
        self.assertEqual(self.main(), 1)
        self.assertEqual(list(self.tmp.iterdir()), [self.job_file])


if __name__ == "__main__":
    unittest.main()
