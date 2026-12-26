"""Pictures and clips that come INTO BUIA (the counterpart of videogen.py / imagegen.py, which describe what goes out): what a file may be,
what is in it, and the few conversions the rest of the agent needs. No server in here.

  chat          a vision model reads pictures, never video: a clip becomes a few frames (sample_jpegs)
  Image panel   a picture, or one frame of a clip, is the base of an image-to-image job (frame_png)
  Video panel   a picture, or the last frame of a clip, is where a new clip starts; the new clip can be joined after the old one (join)

Everything goes through one ffmpeg (the imageio-ffmpeg wheel, hash-locked like the rest). A file that comes from outside is never trusted:
its kind is read from its first bytes (not from its name or the browser's word), ffmpeg is told which reader to use (so a playlist or
script cannot make it open other files or addresses) and may open files only (-protocol_whitelist file), the bytes are copied into a
private temp folder under a constant name, and the command line holds nothing but constants and numbers this module computed.
"""
import base64
import re
import subprocess  # nosec  # nosemgrep: dangerous-subprocess-use-audit (ffmpeg binary, constants and numbers; see above)
import tempfile
from pathlib import Path

# extension -> (kind, MIME type, ffmpeg reader). jpg is the one extension of JPEG; gif is read as a picture (its first frame).
TYPES = {"png": ("image", "image/png", "png_pipe"), "jpg": ("image", "image/jpeg", "jpeg_pipe"), "webp": ("image", "image/webp", "webp_pipe"),
         "gif": ("image", "image/gif", "gif"), "webm": ("video", "video/webm", "matroska"), "mp4": ("video", "video/mp4", "mov"),
         "mov": ("video", "video/quicktime", "mov")}
NAME_RE = re.compile(r"[0-9]{8}-[0-9]{6}-[a-z0-9-]+\.(?:" + "|".join(TYPES) + ")")  # file names of buia/inputs/ and buia/generated/
MAX_BYTES = {"image": 25_000_000, "video": 100_000_000}
MAX_PIXELS = 40_000_000  # width x height of a picture or a video frame
MAX_SECONDS = 600  # a longer clip is refused: frames and joins would take minutes
FFMPEG_TIMEOUT = 180  # seconds for one ffmpeg run (a join re-encodes)
FALLBACK_FPS = 16


class MediaError(ValueError):
    """Something about the file or the request that the user can fix; the message is shown as it is."""


def sniff(head: bytes) -> str | None:
    """The extension (a key of TYPES) of what the first bytes say the file is, or None."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head.startswith(b"\x1a\x45\xdf\xa3") and b"webm" in head[:64]:  # EBML header whose DocType is webm (a Matroska file is not played by browsers)
        return "webm"
    if head[4:8] == b"ftyp":
        return "mov" if head[8:12] == b"qt  " else "mp4"
    return None


def data_url(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def fit_filter(longest: int) -> str:
    """The ffmpeg filter that fits a frame into longest x longest: same shape, both sides even, never larger. ffmpeg works it out from the
    frame it has decoded, which a phone's rotation tag has already turned; the size in the file's header is the unturned one."""
    scale = f"min(1,{int(longest)}*pow(max(iw,ih),-1))"  # written without a slash: no argument of the command line looks like a path
    return f"scale=w='max(2,round(iw*{scale}*0.5)*2)':h='max(2,round(ih*{scale}*0.5)*2)'"


_SIZE = re.compile(r"\b(\d{2,5})x(\d{2,5})\b")  # not the 0x31637661 of a codec tag: the hex digits have no \b before the x
_DURATION = re.compile(r"Duration: (\d+):(\d\d):(\d\d(?:\.\d+)?)")
_TIME = re.compile(r"time=(\d+):(\d\d):(\d\d(?:\.\d+)?)")
_FPS = re.compile(r"([\d.]+) fps")
_ROTATION = re.compile(r"rotation of (-?[\d.]+) degrees")


def _seconds(m: re.Match) -> float:
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])


class Work:
    """A private temp folder holding one file under the constant name in.bin; ffmpeg runs inside it, so no path of ours is in a command line."""

    def __init__(self, raw: bytes, ext: str, second: tuple[bytes, str] | None = None):
        if ext not in TYPES:
            raise MediaError("unsupported file type")
        self.ext, self.second_ext = ext, second[1] if second else None
        self._dir = tempfile.TemporaryDirectory(prefix="buia-media-")
        self.dir = Path(self._dir.name)
        (self.dir / "in.bin").write_bytes(raw)
        if second:
            if second[1] not in TYPES:
                raise MediaError("unsupported file type")
            (self.dir / "in2.bin").write_bytes(second[0])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._dir.cleanup()

    def run(self, args: list[str], ok_codes=(0,)) -> subprocess.CompletedProcess:
        import imageio_ffmpeg  # imported here: the module (and its tests) loads without the wheel

        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-y", "-protocol_whitelist", "file", *args]
        try:
            done = subprocess.run(cmd, cwd=self.dir, capture_output=True, timeout=FFMPEG_TIMEOUT)  # nosec
        except subprocess.TimeoutExpired:
            raise MediaError("the file took too long to process") from None
        except OSError as e:
            raise MediaError(f"ffmpeg could not be started ({type(e).__name__})") from None
        if done.returncode not in ok_codes:
            tail = done.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["unknown error"]
            raise MediaError(f"the file could not be read as {TYPES[self.ext][0]}: {tail[0][:200]}")
        return done

    def _in(self, n: int = 1) -> list[str]:
        ext = self.ext if n == 1 else self.second_ext
        return ["-f", TYPES[ext][2], "-i", "in.bin" if n == 1 else "in2.bin"]

    def info(self) -> dict:
        """{"kind", "width", "height", "duration" (seconds, None for a picture), "fps"}: what ffmpeg says about the file, checked against the limits."""
        kind = TYPES[self.ext][0]
        text = self.run(self._in(), ok_codes=(0, 1)).stderr.decode("utf-8", "replace")  # no output file: ffmpeg prints the input and exits with 1
        if "Video:" not in text:
            raise MediaError(f"no picture found in this {kind}")
        size = _SIZE.search(text.split("Video:", 1)[1])
        if not size:
            raise MediaError(f"the size of this {kind} could not be read")
        width, height = int(size[1]), int(size[2])
        turn = _ROTATION.search(text)  # a phone video filmed upright is stored on its side: ffmpeg turns the frames, so the sides swap
        if turn and round(abs(float(turn[1]))) % 180 == 90:
            width, height = height, width
        if width * height > MAX_PIXELS:
            raise MediaError(f"the {kind} is larger than {MAX_PIXELS // 1_000_000} megapixels")
        out = {"kind": kind, "width": width, "height": height, "duration": None, "fps": None}
        if kind == "video":
            m = _DURATION.search(text)
            if m:
                out["duration"] = _seconds(m)
            else:  # no length in the header (some WebM writers): decode to the end and read the time ffmpeg reports
                times = _TIME.findall(self.run([*self._in(), "-an", "-f", "null", "-"]).stderr.decode("utf-8", "replace"))
                out["duration"] = _seconds(re.match(r"(\d+):(\d\d):(\d\d(?:\.\d+)?)", ":".join(times[-1]))) if times else None
            fps = _FPS.search(text.split("Video:", 1)[1])
            out["fps"] = float(fps[1]) if fps else None
            if out["duration"] is None or out["duration"] <= 0:
                raise MediaError("the length of this video could not be read")
            if out["duration"] > MAX_SECONDS:
                raise MediaError(f"the video is longer than {MAX_SECONDS // 60} minutes")
        return out

    def frame(self, at: str | float, out_ext: str, size: tuple[int, int] | None = None, cover: bool = False, longest: int = 0) -> bytes:
        """One picture as png or jpg bytes. at: "first", "last" or seconds into a video (a picture has one frame, whatever at says).
        size: scaled to this (w, h); cover=True fills it and crops the overflow, otherwise it is stretched to it. longest: see fit_filter()."""
        if out_ext not in ("png", "jpg"):
            raise MediaError("a frame is a png or a jpg")
        video = TYPES[self.ext][0] == "video"
        args = []
        if video and at == "last":
            args += ["-sseof", "-1"]  # the last second is decoded and each frame overwrites the output: the last one stays
        elif video and at != "first":
            args += ["-ss", f"{float(at):.3f}"]
        args += self._in()
        filters = [fit_filter(longest)] if longest else []
        if size:
            w, h = size
            filters.append(f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}" if cover else f"scale={w}:{h}")
        filters.append("format=rgb24" if out_ext == "png" else "format=yuvj420p")
        args += ["-vf", ",".join(filters), "-an"]
        args += ["-update", "1"] if video and at == "last" else ["-frames:v", "1"]
        args += ["-q:v", "4"] if out_ext == "jpg" else []
        name = f"out.{out_ext}"
        self.run([*args, name])
        path = self.dir / name
        if not path.is_file() or path.stat().st_size == 0:
            raise MediaError("no frame could be read at that point")
        return path.read_bytes()

    def join(self, width: int, height: int, fps: float) -> bytes:
        """in.bin followed by in2.bin as one webm of width x height at fps. The second clip's first frame is dropped: it is the first one's last."""
        w, h = width - width % 2, height - height % 2
        graph = (f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,fps={fps:.3f}[a];"
                 f"[1:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,fps={fps:.3f},trim=start_frame=1,setpts=PTS-STARTPTS[b];"
                 "[a][b]concat=n=2:v=1:a=0[v]")
        self.run([*self._in(1), *self._in(2), "-filter_complex", graph, "-map", "[v]", "-an", "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p",
                  "-b:v", "0", "-crf", "30", "-row-mt", "1", "out.webm"])
        return (self.dir / "out.webm").read_bytes()


# ---------- what the agent calls ----------
def describe(raw: bytes) -> tuple[str, dict]:
    """(extension, info) of an uploaded file, or MediaError. The size limit of its kind is checked here too."""
    ext = sniff(raw[:64])
    if ext is None:
        raise MediaError("this is not a PNG, JPEG, WebP or GIF picture, or a WebM, MP4 or MOV video")
    kind = TYPES[ext][0]
    if len(raw) > MAX_BYTES[kind]:
        raise MediaError(f"a {kind} can be at most {MAX_BYTES[kind] // 1_000_000} MB")
    with Work(raw, ext) as w:
        return ext, w.info()


def sample_jpegs(raw: bytes, ext: str, count: int, longest: int) -> list[tuple[float, bytes]]:
    """(second, jpeg) for a picture (one entry) or `count` frames spread over a video, each at most longest pixels on its long side."""
    with Work(raw, ext) as w:
        info = w.info()
        if info["kind"] == "image":
            return [(0.0, w.frame("first", "jpg", longest=longest))]
        step = info["duration"] / count
        return [(round((i + 0.5) * step, 2), w.frame((i + 0.5) * step, "jpg", longest=longest)) for i in range(count)]


def frame_png(raw: bytes, ext: str, at: str | float, size: tuple[int, int]) -> bytes:
    """The frame at `at` of a picture or video as a png of exactly size (w, h): scaled to fill it, the overflow cropped."""
    with Work(raw, ext) as w:
        return w.frame(at, "png", size, cover=True)


def join_videos(first: bytes, first_ext: str, second: bytes, second_ext: str) -> bytes:
    """The two clips one after the other as a webm that has the first one's size and frame rate."""
    with Work(first, first_ext, (second, second_ext)) as w:
        info = w.info()
        return w.join(info["width"], info["height"], info["fps"] or FALLBACK_FPS)
