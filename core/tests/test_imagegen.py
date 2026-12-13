"""Tests for agent/imagegen.py: the parameters of the Image panel and how a form becomes the body of an img_gen job (standard library only).

Run from core:  python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1] / "agent"
if AGENT_DIR.is_dir():
    sys.path.insert(0, str(AGENT_DIR))
import imagegen  # noqa: E402
import videogen  # noqa: E402

CAPS = {"side": 768, "steps": 50}
BadValue = videogen.BadValue


def body(**values):
    return imagegen.build_body({"prompt": "a red fox"} | values, CAPS)


class FieldTests(unittest.TestCase):
    def test_the_form_and_its_limits(self):
        f = {x["key"]: x for x in imagegen.fields(CAPS)}
        self.assertEqual(list(f), ["source", "frame", "strength", "negative_prompt", "width", "height", "steps", "cfg_scale", "sampler", "seed"])
        self.assertEqual((f["width"]["min"], f["width"]["max"], f["width"]["default"]), (256, 768, 512))
        self.assertEqual((f["steps"]["max"], f["steps"]["default"], f["cfg_scale"]["default"], f["sampler"]["default"]), (50, None, None, None))

    def test_the_models_own_flags_show_as_hints(self):
        f = {x["key"]: x for x in imagegen.fields(CAPS, {"steps": "8", "cfg_scale": "1.0", "sampler": "euler"})}
        self.assertEqual((f["steps"]["placeholder"], f["cfg_scale"]["placeholder"], f["sampler"]["placeholder"]), ("8", "1.0", "euler"))
        g = {x["key"]: x for x in imagegen.fields(CAPS)}
        self.assertEqual(g["steps"]["placeholder"], "model default")

    def test_the_limits_come_from_the_caps(self):
        f = {x["key"]: x for x in imagegen.fields({"side": 1024, "steps": 30})}
        self.assertEqual((f["width"]["max"], f["height"]["max"], f["steps"]["max"]), (1024, 1024, 30))


class BodyTests(unittest.TestCase):
    def test_defaults_send_only_what_the_user_set(self):
        b = body(seed="7")
        self.assertEqual(b, {"prompt": "a red fox", "seed": 7, "width": 512, "height": 512, "output_format": "png"})

    def test_optional_values_reach_the_job(self):
        b = body(seed="3", width="640", height="384", steps="12", cfg_scale="3.5", sampler="euler_a", negative_prompt="  blurry ")
        self.assertEqual(b["sample_params"], {"sample_steps": 12, "guidance": {"txt_cfg": 3.5}, "sample_method": "euler_a"})
        self.assertEqual((b["width"], b["height"], b["negative_prompt"], b["prompt"]), (640, 384, "blurry", "a red fox"))

    def test_an_empty_optional_field_sends_nothing(self):
        for empty in ("", "  ", None):
            self.assertNotIn("sample_params", body(steps=empty, cfg_scale=empty, sampler=empty), repr(empty))
        self.assertNotIn("negative_prompt", body(negative_prompt="   "))

    def test_a_random_seed_is_made_and_kept_in_range(self):
        seeds = {body(seed="-1")["seed"] for _ in range(5)} | {body()["seed"]}
        self.assertTrue(all(0 <= s <= videogen.MAX_SEED for s in seeds))
        self.assertGreater(len(seeds), 1)

    def test_bad_values_are_refused_with_a_message(self):
        for values, text in [({"prompt": "  "}, "prompt"), ({"prompt": None}, "prompt"), ({"width": "250"}, "between 256 and 768"),
                             ({"width": "800"}, "between 256 and 768"), ({"height": "500"}, "multiples of 16"), ({"width": "512.5"}, "whole number"),
                             ({"steps": "51"}, "between 1 and 50"), ({"steps": "0"}, "between 1 and 50"), ({"steps": "2.5"}, "whole number"),
                             ({"cfg_scale": "21"}, "between 1 and 20"), ({"cfg_scale": "x"}, "number"), ({"cfg_scale": "nan"}, "between 1 and 20"),
                             ({"sampler": "fancy"}, "Sampler must be one of"), ({"seed": "-2"}, "between -1"), ({"negative_prompt": "x" * 2001}, "at most 2000"),
                             ({"negative_prompt": 5}, "at most 2000")]:
            with self.subTest(values=values):
                with self.assertRaises(BadValue) as ctx:
                    imagegen.build_body({"prompt": "a red fox"} | values, CAPS)
                self.assertIn(text, str(ctx.exception))
        with self.assertRaises(BadValue):
            imagegen.build_body(["not", "a", "dict"], CAPS)

    def test_a_bool_is_not_a_number(self):
        with self.assertRaises(BadValue):
            body(steps=True)

    def test_every_sampler_of_the_video_form_is_accepted(self):
        for name in videogen.SAMPLERS:
            self.assertEqual(body(sampler=name)["sample_params"]["sample_method"], name)

    def test_the_progress_log_is_the_image_servers(self):
        self.assertEqual(imagegen.LOG_NAME, "active-image.log")  # sd-run.sh names the log after active-image.args


if __name__ == "__main__":
    unittest.main()
