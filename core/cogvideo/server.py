"""CogVideoX-2b (text to video) and CogVideoX-5b-I2V (picture to video) behind the same small HTTP API the agent already uses for
stable-diffusion.cpp's sd-server (only what the agent calls). A request with "init_image" (a base64 png of exactly 720x480) goes to the I2V
model, one without goes to the 2b model; the agent decides which of the two the user chose.
  GET  /sdcpp/v1/capabilities            -> {"supported_modes": ["vid_gen"], "model": {"stem": "CogVideoX-2b"}}
  POST /sdcpp/v1/vid_gen                 -> 202 {"poll_url": "/sdcpp/v1/jobs/<id>"}   (409 while another job runs)
  GET  /sdcpp/v1/jobs/<id>               -> {"status": "running" | "completed" | "failed", "result": {..., "result_url": ...} | "error": "..."}
                                            a running job also has "progress": {"phase": "text" | "loading" | "sampling" | "decoding" | "saving", "step": i, "steps": N}
  GET  /sdcpp/v1/jobs/<id>/result        -> the finished video (video/webm); the result_url of a completed job
  POST /sdcpp/v1/jobs/<id>/cancel        -> 200; a running job's process is stopped and the job ends as "cancelled" (sd-server cannot do this)
Each job runs generate.py in a fresh process, so this server itself never touches the GPU and idles at no VRAM. No imports beyond the
standard library on purpose: torch and diffusers are only loaded by the job.
"""
import base64
import binascii
import json
import os
import re
import secrets
import shutil
import struct
import subprocess  # nosec B404
import sys
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT, FRAMES, FPS = 720, 480, 49, 8   # fixed by the model; same values as generate.py
MIN_STEPS, MAX_STEPS, DEFAULT_STEPS = 1, 50, 50
MIN_GUIDANCE, MAX_GUIDANCE, DEFAULT_GUIDANCE = 1.0, 20.0, 6.0   # the default is the model card's value, same as generate.py
MAX_NEGATIVE = 2000                            # characters
MAX_IMAGE = 8 * 1024 * 1024                    # bytes of the decoded png (a 720x480 one is far smaller)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JOB_ID_RE = re.compile(r"[0-9a-f]{32}")
JOBS: dict[str, dict] = {}                     # id -> {"status", "result" | "error"}; only the newest few are kept
JOB_FILES: dict[str, Path] = {}                # id -> finished video file in the temp folder; kept exactly as long as the job is
PROCS: dict[str, subprocess.Popen] = {}        # id -> the generate.py process of a running job
LOCK = threading.Lock()


def job_path(jid: str, suffix: str) -> Path:
    if not JOB_ID_RE.fullmatch(jid):
        raise ValueError("invalid video job id")
    if suffix not in (".webm", ".webm.progress"):
        raise ValueError("invalid video job file suffix")
    base = os.path.normpath(tempfile.gettempdir())
    full = os.path.normpath(os.path.join(base, f"{jid}{suffix}"))
    if not full.startswith(base + os.sep):
        raise ValueError("invalid video job id")
    return Path(full)


def run_job(jid: str, body: dict) -> None:
    out = job_path(jid, ".webm")
    job_file = out.with_suffix(".json")
    try:
        job_file.write_text(json.dumps(body | {"out": str(out)}), encoding="utf-8")
        proc = subprocess.Popen(  # nosec  # nosemgrep: dangerous-subprocess-use-audit (our own generate.py and a job file named by a validated hex id)
            [sys.executable, str(HERE / "generate.py"), str(job_file)])
        with LOCK:
            PROCS[jid] = proc
            job = JOBS.get(jid)
            cancelled = job is None or job.get("cancelling")
        if cancelled:  # the cancel came before the process existed
            proc.terminate()
        rc = proc.wait()
        err = Path(str(out) + ".error")
        if rc == 0 and out.exists():  # finished before a cancel could stop it: the video is kept
            result = {"output_format": "webm", "frame_count": FRAMES, "fps": FPS, "result_url": f"/sdcpp/v1/jobs/{jid}/result"}
            with LOCK:
                if jid in JOBS:
                    JOB_FILES[jid] = out  # the file first: a poll that sees "completed" must find it
                    JOBS[jid] = {"status": "completed", "result": result}
        else:
            msg = err.read_text(encoding="utf-8") if err.exists() else f"the generation process ended with code {rc}" + \
                  (" (killed: probably out of memory, CogVideoX needs about 12 GB of free RAM, see README)" if rc in (-9, 137) else "")
            with LOCK:
                job = JOBS.get(jid)
                if job is not None:
                    JOBS[jid] = {"status": "cancelled", "error": "job cancelled by client"} if job.get("cancelling") else {"status": "failed", "error": msg}
    except OSError as e:  # no job file or no process: end the job, or it stays "running" and every later POST gets a 409
        with LOCK:
            if jid in JOBS:
                JOBS[jid] = {"status": "failed", "error": f"the generation job could not be run: {e}"}
    finally:
        with LOCK:
            PROCS.pop(jid, None)
        if jid not in JOB_FILES:  # a finished video stays until its job is dropped from JOBS
            out.unlink(missing_ok=True)
        for f in (job_file, Path(str(out) + ".error"), Path(str(out) + ".progress"), Path(str(out) + ".progress.tmp")):
            f.unlink(missing_ok=True)


def read_progress(jid: str) -> dict | None:
    """What generate.py last reported for a running job, or None (not started yet, or unreadable)."""
    try:
        p = json.loads(job_path(jid, ".webm.progress").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return p if isinstance(p, dict) else None


def check_image(raw) -> str:
    """"" when raw is a base64 png of exactly WIDTH x HEIGHT, else the reason it is not."""
    too_big = f"init_image must be a base64 png of at most {MAX_IMAGE // 1024 // 1024} MB"
    if not isinstance(raw, str) or len(raw) > MAX_IMAGE * 4 // 3 + 4:
        return too_big
    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError):
        return "init_image is not valid base64"
    if len(data) > MAX_IMAGE:
        return too_big
    if len(data) < 24 or not data.startswith(PNG_MAGIC) or data[12:16] != b"IHDR":
        return "init_image must be a png"
    size = struct.unpack(">II", data[16:24])
    if size != (WIDTH, HEIGHT):
        return f"init_image must be {WIDTH}x{HEIGHT} ({size[0]}x{size[1]} was sent)"
    return ""


def check(req: dict) -> tuple[dict | None, str]:
    """Returns (job for generate.py, "") or (None, reason)."""
    prompt = req.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return None, "empty prompt"
    for key, want in (("width", WIDTH), ("height", HEIGHT), ("video_frames", FRAMES)):
        if req.get(key, want) != want:
            return None, f"CogVideoX makes {WIDTH}x{HEIGHT} videos of {FRAMES} frames only ({key} was {req[key]})"
    if req.get("output_format", "webm") != "webm":
        return None, "output_format must be webm"
    sample_params = req.get("sample_params")
    if sample_params is not None and not isinstance(sample_params, dict):
        return None, "sample_params must be an object"
    steps = (sample_params or {}).get("sample_steps", DEFAULT_STEPS)
    if isinstance(steps, bool) or not isinstance(steps, int) or not MIN_STEPS <= steps <= MAX_STEPS:
        return None, f"sample_steps must be an integer from {MIN_STEPS} to {MAX_STEPS}"
    negative = req.get("negative_prompt", "")
    if not isinstance(negative, str) or len(negative) > MAX_NEGATIVE:
        return None, f"negative_prompt must be text of at most {MAX_NEGATIVE} characters"
    guidance_params = (sample_params or {}).get("guidance")
    if guidance_params is not None and not isinstance(guidance_params, dict):
        return None, "sample_params.guidance must be an object"
    guidance = (guidance_params or {}).get("txt_cfg", DEFAULT_GUIDANCE)
    if isinstance(guidance, bool) or not isinstance(guidance, (int, float)) or not MIN_GUIDANCE <= guidance <= MAX_GUIDANCE:
        return None, f"guidance.txt_cfg must be a number from {MIN_GUIDANCE} to {MAX_GUIDANCE}"
    seed = req.get("seed", -1)
    if isinstance(seed, bool) or not isinstance(seed, int):
        return None, "seed must be an integer"
    job = {"prompt": prompt.strip(), "negative": negative.strip(), "guidance": float(guidance), "steps": steps,
           "seed": seed if seed >= 0 else secrets.randbelow(2**32)}
    if req.get("init_image") is not None:
        if why := check_image(req["init_image"]):
            return None, why
        job["image"] = req["init_image"]  # the I2V model starts from this picture; without one the job is text to video
    return job, ""


class Handler(BaseHTTPRequestHandler):
    def reply(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/sdcpp/v1/capabilities":
            self.reply(200, {"supported_modes": ["vid_gen"], "model": {"stem": "CogVideoX-2b"}})
            return
        if self.path.startswith("/sdcpp/v1/jobs/"):
            jid, _, tail = self.path[len("/sdcpp/v1/jobs/"):].partition("/")
            if tail == "result":
                self.send_result(jid)
                return
            if not tail and (job := JOBS.get(jid)):
                if job["status"] == "running" and (progress := read_progress(jid)):
                    job = job | {"progress": progress}
                self.reply(200, job)
                return
        self.reply(404, {"error": "not found"})

    def send_result(self, jid: str) -> None:
        with LOCK:  # opened under the lock so that dropping the job cannot delete the file in between; the download runs outside it,
            path = JOB_FILES.get(jid)  # so a client that stops reading cannot hold up the next job
            try:
                f = path.open("rb") if path else None
            except OSError:
                f = None
        if not f:
            self.reply(404, {"error": "no video for this job"})
            return
        with f:
            self.send_response(200)
            self.send_header("Content-Type", "video/webm")
            self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size))
            self.end_headers()
            try:
                shutil.copyfileobj(f, self.wfile, 64 * 1024)
            except (BrokenPipeError, ConnectionResetError):  # the client left; nobody to tell
                pass

    def cancel(self, jid: str) -> None:
        with LOCK:
            job = JOBS.get(jid)
            proc = None
            if job and job["status"] == "running":
                job["cancelling"] = True  # run_job turns this into the final "cancelled" once the process is gone
                proc = PROCS.get(jid)
        if not job:
            self.reply(404, {"error": "job not found"})
            return
        if proc:
            proc.terminate()  # SIGTERM: nothing in generate.py catches it, so the process and its GPU memory go at once
        self.reply(200, job)

    def do_POST(self):
        prefix, suffix = "/sdcpp/v1/jobs/", "/cancel"
        if self.path.startswith(prefix) and self.path.endswith(suffix) and len(self.path) > len(prefix + suffix):
            self.cancel(self.path[len(prefix):-len(suffix)])
            return
        if self.path != "/sdcpp/v1/vid_gen":
            self.reply(404, {"error": "not found"})
            return
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError:
            self.reply(400, {"error": "body is not JSON"})
            return
        job, why = check(req) if isinstance(req, dict) else (None, "body must be a JSON object")
        if not job:
            self.reply(400, {"error": why})
            return
        with LOCK:
            if any(j["status"] == "running" for j in JOBS.values()):
                self.reply(409, {"error": "a video is already being made; wait for it"})
                return
            jid = uuid.uuid4().hex
            for old in list(JOBS)[:-3]:  # keep the newest few results
                del JOBS[old]
                if old_file := JOB_FILES.pop(old, None):
                    old_file.unlink(missing_ok=True)  # a download that already opened it keeps reading
            JOBS[jid] = {"status": "running"}
        threading.Thread(target=run_job, args=(jid, job), daemon=True).start()
        self.reply(202, {"id": jid, "poll_url": f"/sdcpp/v1/jobs/{jid}"})

    def log_message(self, fmt, *args):  # polls every 2 s would fill the log
        pass


if __name__ == "__main__":
    port = int(os.getenv("PORT", "1234"))
    print(f"cogvideo: listening on :{port}", flush=True)
    # Only the private Compose network reaches this service; it publishes no host port.
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()  # nosec
