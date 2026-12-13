"""The Image panel's logic, with no server in it: which parameters an image model takes and how a form becomes the body of an sd-server
img_gen job. It is the image counterpart of videogen.py and shares its field helpers, its sampler list and its progress reader.

Only stable-diffusion.cpp's sd-server makes images (agent.py _sd_job). Its job API has no progress: the sampling steps are only printed in
its output, which sd-run.sh copies to a log file named after the image server's active file (active-image.args -> active-image.log).
Steps, guidance and sampler are optional here: distilled models (Z-Image Turbo, FLUX.1 schnell) need their own values, so an empty field
sends nothing and the model keeps the flags it was started with. The limits (largest side, most steps) are agent.py's; it passes them as `caps`.
"""
import secrets

from videogen import MAX_NEGATIVE, MAX_SEED, SAMPLERS, BadValue, _blank, _num, number, source_fields, source_request as _source

LOG_NAME = "active-image.log"


def fields(caps: dict, hints: dict | None = None) -> list[dict]:
    """The parameters of the image form, in order. hints: what the model's own flags set (steps, cfg_scale, sampler)."""
    hints = hints or {}
    side, steps = caps["side"], caps["steps"]
    return [*source_fields(False),
            number("strength", "Strength", float, 0.05, 1, 0.05, None, "With a base: 1 ignores it, a low value keeps most of it.", "0.75"),
            {"key": "negative_prompt", "label": "Negative prompt", "type": "text", "default": "", "placeholder": "",
             "help": "What to keep out of the image."},
            number("width", "Width", int, 256, side, 16, 512, f"Multiple of 16, from 256 to {side}."),
            number("height", "Height", int, 256, side, 16, 512, f"Multiple of 16, from 256 to {side}."),
            number("steps", "Steps", int, 1, steps, 1, None, f"Up to {steps}. More steps take longer.", hints.get("steps")),
            number("cfg_scale", "Guidance (cfg) scale", float, 1, 20, 0.5, None, "How closely the image follows the prompt.", hints.get("cfg_scale")),
            {"key": "sampler", "label": "Sampler", "type": "select", "options": list(SAMPLERS), "default": None,
             "placeholder": hints.get("sampler") or "model default", "help": "Empty keeps the sampler the model was started with."},
            number("seed", "Seed", int, -1, MAX_SEED, 1, -1, "-1 picks a random one. The same seed and settings make the same image.")]


def build_body(values: dict, caps: dict) -> dict:
    """The JSON body of the img_gen job for these form values. Raises BadValue with a message for the user. The seed is always set, so the
    caller can show which one was used."""
    if not isinstance(values, dict):
        raise BadValue("the form values must be an object")
    prompt = values.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise BadValue("write a prompt first")
    spec = {f["key"]: f for f in fields(caps)}
    negative = values.get("negative_prompt")
    negative = "" if negative is None else negative
    if not isinstance(negative, str) or len(negative) > MAX_NEGATIVE:
        raise BadValue(f"Negative prompt must be text of at most {MAX_NEGATIVE} characters")
    width, height = _num(values, spec["width"], int), _num(values, spec["height"], int)
    if width % 16 or height % 16:
        raise BadValue("Width and height must be multiples of 16")
    seed = _num(values, spec["seed"], int)
    body = {"prompt": prompt.strip(), "seed": seed if seed >= 0 else secrets.randbelow(MAX_SEED + 1), "width": width, "height": height,
            "output_format": "png"}
    if negative.strip():
        body["negative_prompt"] = negative.strip()
    sample = {}
    steps, cfg = _num(values, spec["steps"], int), _num(values, spec["cfg_scale"], float)
    if steps is not None:
        sample["sample_steps"] = steps
    if cfg is not None:
        sample["guidance"] = {"txt_cfg": cfg}
    sampler = values.get("sampler")
    if not _blank(sampler):
        if sampler not in SAMPLERS:
            raise BadValue(f"Sampler must be one of: {', '.join(SAMPLERS)}")  # sd-server would ignore an unknown name without a word
        sample["sample_method"] = sampler
    if sample:
        body["sample_params"] = sample
    return body


def source_request(values: dict, caps: dict) -> dict | None:
    """{"name", "frame", "strength"} when the form names a base picture, else None. Raises BadValue with a message for the user."""
    src = _source(values)
    if src is None:
        return None
    strength = _num(values, {f["key"]: f for f in fields(caps)}["strength"], float)
    return {"name": src["name"], "frame": src["frame"], "strength": 0.75 if strength is None else strength}
