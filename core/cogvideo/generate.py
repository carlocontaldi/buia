"""One CogVideoX-2b job, run in its own process by server.py: when it ends, all of its VRAM and RAM go back to the system.

usage: python generate.py <job.json>      job: {"prompt": str, "seed": int, "steps": int, "out": "<path>.webm", optional "negative": str, "guidance": float}
On failure it writes the message to "<out>.error" and exits with 1. While it runs it keeps "<out>.progress" up to date (server.py shows it to the dashboard).

Two stages, so that it fits an 8 GB GPU:
  1. the T5-XXL text encoder (9.5 GB in fp16, bigger than the GPU) turns the prompt into embeddings on the CPU, then is freed;
  2. the 3.4 GB transformer and the VAE take turns on the GPU (enable_model_cpu_offload) to denoise and decode.
The model fixes the format: 720x480, 49 frames at 8 fps (6 s), prompts of at most 226 tokens, English only.
"""
import gc
import json
import os
import re
import subprocess  # nosec B404
import sys
import tempfile
from pathlib import Path

MODEL = Path(os.getenv("COG_MODEL_DIR", "/models/CogVideoX-2b"))  # the folder the Settings panel downloads (sdmodels/CogVideoX-2b)
WIDTH, HEIGHT, FRAMES, FPS, GUIDANCE = 720, 480, 49, 8, 6.0      # model card values
MAX_TOKENS = 226


def report(out: str, phase: str, step: int = 0, steps: int = 0) -> None:
    """Tells server.py where this job is. The file is replaced in one step, so a reader never sees half of it."""
    tmp = out + ".progress.tmp"
    try:
        Path(tmp).write_text(json.dumps({"phase": phase, "step": step, "steps": steps}), encoding="utf-8")
        os.replace(tmp, out + ".progress")
    except OSError:
        pass  # progress is only information: a full disk must not cost the video


def embed(prompt: str, negative: str = ""):
    """(prompt, negative prompt) -> embeddings, fp16 as the transformer wants them."""
    import torch
    from diffusers import CogVideoXPipeline

    pipe = CogVideoXPipeline.from_pretrained(MODEL, transformer=None, vae=None, dtype=torch.bfloat16)  # text encoder only
    with torch.no_grad():
        pos, neg = pipe.encode_prompt(prompt, negative_prompt=negative, do_classifier_free_guidance=True, num_videos_per_prompt=1,
                                      max_sequence_length=MAX_TOKENS, device="cpu", dtype=torch.bfloat16)
    return pos.to(torch.float16), neg.to(torch.float16)


def render(pos, neg, steps: int, seed: int, device: str = "cuda", guidance: float = GUIDANCE, report=lambda *a: None):
    """Embeddings -> uint8 frames (FRAMES, HEIGHT, WIDTH, 3). report(phase, step, steps) is called as it goes."""
    import numpy as np
    import torch
    from diffusers import CogVideoXPipeline

    report("loading")
    pipe = CogVideoXPipeline.from_pretrained(MODEL, text_encoder=None, tokenizer=None, dtype=torch.float16)  # no text encoder
    if device == "cuda":
        pipe.enable_model_cpu_offload()  # transformer and VAE take turns on the GPU
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()

    def progress(_pipe, i, _t, kwargs):
        print(f"step {i + 1}/{steps}", flush=True)  # shows up in: docker compose logs cogvideo
        report("sampling", i + 1, steps)
        if i + 1 == steps:
            report("decoding")  # the VAE decodes inside the pipe call, after the last step
        return kwargs

    dev = torch.device(device)  # the embeddings go where the generator is
    pos = pos.to(dev)
    neg = neg.to(dev)

    report("sampling", 0, steps)
    frames = pipe(prompt_embeds=pos, negative_prompt_embeds=neg, height=HEIGHT, width=WIDTH, num_frames=FRAMES,
                  num_inference_steps=steps, guidance_scale=guidance, generator=torch.Generator(device).manual_seed(seed),
                  output_type="np", callback_on_step_end=progress).frames[0]
    return (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)


def write_webm(frames, path: Path) -> None:
    import imageio_ffmpeg

    base = os.path.realpath(tempfile.gettempdir())
    output = os.path.realpath(path)
    name = os.path.basename(output)
    if os.path.dirname(output) != base or not re.fullmatch(r"[0-9a-f]{32}\.webm", name):
        raise ValueError("job output must be a generated file in the temporary directory")
    output = os.path.join(base, name)

    if tuple(frames.shape[1:]) != (HEIGHT, WIDTH, 3):  # the pipeline is asked for exactly this size
        raise ValueError(f"frames must be {WIDTH}x{HEIGHT} RGB, got shape {tuple(frames.shape)}")
    # ffmpeg writes into a private folder this process makes, and the size on its command line is the model's constant one,
    # so no part of the command line comes from the job file or the generated frames; the finished video then replaces the
    # checked output name in one step.
    with tempfile.TemporaryDirectory(dir=base) as work:
        scratch = os.path.join(work, "video.webm")
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
               "-r", str(FPS), "-i", "-", "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-b:v", "0", "-crf", "30", scratch]
        subprocess.run(cmd, input=frames.tobytes(), check=True)  # nosec  # nosemgrep: dangerous-subprocess-use-audit (ffmpeg binary, constants and a path in a private temp folder)
        os.replace(scratch, output)


def generated(name: str) -> str:
    """Path in the temp folder of a generated job file (32 hex digits + .json or .webm); ValueError for anything else."""
    base = os.path.realpath(tempfile.gettempdir())
    full = os.path.realpath(os.path.join(base, name))
    if not re.fullmatch(r"[0-9a-f]{32}\.(json|webm)", name):
        raise ValueError("job file must be a generated file in the temporary directory")
    if not full.startswith(base + os.sep):
        raise ValueError("job file must be a generated file in the temporary directory")
    return full


def run(job: dict, device: str = "cuda") -> None:
    out = generated(os.path.basename(str(job["out"])))  # the supplied name only picks a generated file of the temp folder
    if os.path.dirname(os.path.realpath(str(job["out"]))) != os.path.dirname(out) or not out.endswith(".webm"):
        raise ValueError("job output must be a generated file in the temporary directory")
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("no GPU visible in the cogvideo container (check the NVIDIA driver and Docker Desktop's WSL2 backend)")
    def say(phase: str, step: int = 0, steps: int = 0) -> None:
        report(out, phase, step, steps)

    say("text")
    pos, neg = embed(job["prompt"], job.get("negative", ""))
    gc.collect()  # the text encoder is out of scope here: give its 9.5 GB back before the transformer loads
    frames = render(pos, neg, job["steps"], job["seed"], device, job.get("guidance", GUIDANCE), say)
    say("saving")
    write_webm(frames, Path(out))


def read_job(path: str) -> dict:
    supplied = os.path.realpath(path)
    if os.path.dirname(supplied) != os.path.realpath(tempfile.gettempdir()):
        raise ValueError("job file must be a generated file in the temporary directory")
    job_file = generated(os.path.basename(supplied))
    if not job_file.endswith(".json"):
        raise ValueError("job file must be a generated file in the temporary directory")
    with open(job_file, encoding="utf-8") as f:
        job = json.load(f)
    if not isinstance(job, dict) or not isinstance(job.get("out"), str) or job["out"] != os.path.splitext(path)[0] + ".webm":
        raise ValueError("job output path does not match the job file")
    return job


if __name__ == "__main__":
    job = None
    error_path = None
    try:
        job = read_job(sys.argv[1])
        error_path = generated(os.path.basename(job["out"])) + ".error"
        run(job)
    except Exception as e:  # the server shows this message to the agent
        if error_path:
            Path(error_path).write_text(f"{type(e).__name__}: {e}"[:500], encoding="utf-8")
        sys.exit(1)
