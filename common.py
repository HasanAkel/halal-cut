"""Shared helpers: ffmpeg discovery, ffprobe wrappers, small utilities."""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
TOOLS_DIR = WORKSPACE / "tools"
MODELS_DIR = WORKSPACE / "models"
OUTPUT_DIR = WORKSPACE / "output"
SAMPLE_DIR = WORKSPACE / "sample"


def utf8_console() -> None:
    """Make print() safe for non-ASCII log text (arrows, names) when stdout
    is redirected to a file on Windows (cp1252 raised UnicodeEncodeError and
    killed a resumed run). Child processes inherit UTF-8 via the env."""
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _exe(name: str) -> str:
    return name + (".exe" if os.name == "nt" else "")


def find_binary(name: str) -> Path:
    """Locate ffmpeg/ffprobe. Search order:
    1. $FFMPEG_DIR / $FFMPEG_BIN env var (dir containing the exe)
    2. PATH
    3. winget Gyan.FFmpeg package location
    4. <workspace>/tools/ffmpeg (manual static-build layout)
    """
    exe = _exe(name)

    env_dir = os.environ.get("FFMPEG_DIR") or os.environ.get("FFMPEG_BIN")
    if env_dir:
        cand = Path(env_dir) / exe
        if cand.is_file():
            return _register(Path(env_dir), cand)

    which = shutil.which(name)
    if which:
        p = Path(which)
        return _register(p.parent, p)

    local_app = os.environ.get("LOCALAPPDATA", "")
    patterns = []
    if local_app:
        patterns.append(
            os.path.join(local_app, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "**", "bin", exe)
        )
    patterns.append(str(TOOLS_DIR / "ffmpeg" / "**" / "bin" / exe))
    patterns.append(str(TOOLS_DIR / "**" / exe))
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            p = Path(hits[-1])  # newest version if several
            return _register(p.parent, p)

    raise FileNotFoundError(
        f"Could not find {exe}. Install with 'winget install Gyan.FFmpeg', "
        f"or set FFMPEG_DIR to the folder containing {exe}."
    )


def _register(bin_dir: Path, exe_path: Path) -> Path:
    """Make sure the found bin dir is on PATH so child processes
    (e.g. DeepFilterNet's internal ffmpeg calls) can use it too."""
    bin_dir = str(bin_dir)
    if bin_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    return exe_path


def ffmpeg() -> Path:
    return find_binary("ffmpeg")


def ffprobe() -> Path:
    return find_binary("ffprobe")


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    """Run a subprocess, echo it, raise on failure."""
    print("+ " + " ".join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def probe(path: str | Path) -> dict:
    """Return ffprobe JSON dict for a media file."""
    cmd = [
        str(ffprobe()), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def audio_streams(info: dict) -> list[dict]:
    return [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]


def pick_primary_audio(info: dict, requested: int | None = None) -> tuple[int, dict]:
    """Choose the primary (dialogue) audio stream.
    Preference: explicit request > disposition.default > most channels > first.
    Returns (index-among-audio-streams, stream-dict)."""
    auds = audio_streams(info)
    if not auds:
        raise RuntimeError("No audio streams found in input")
    if requested is not None:
        return requested, auds[requested]
    for i, s in enumerate(auds):
        if s.get("disposition", {}).get("default"):
            return i, s
    best = max(range(len(auds)), key=lambda i: auds[i].get("channels", 0))
    return best, auds[best]


def duration_of(path: str | Path) -> float:
    info = probe(path)
    d = info.get("format", {}).get("duration")
    if d is not None:
        return float(d)
    for s in info.get("streams", []):
        if "duration" in s:
            return float(s["duration"])
    return 0.0


SEEK_GAP_FRAMES = 1500   # walk (grab) gaps up to ~60 s; seek beyond that


def iter_frames(src: str | Path, indices, seek_gap: int = SEEK_GAP_FRAMES):
    """Yield (frame_idx, frame_bgr) for the requested indices in ascending
    order, reading the video front-to-back.

    Replaces per-request `cap.set(POS_FRAMES)` jumps: those re-decode from
    the previous keyframe for every request and can land on the wrong frame
    on some containers. Here short gaps are walked with grab() (decode
    only, no colour conversion), so frame numbering matches the detect pass
    exactly; only gaps longer than `seek_gap` frames use a seek.
    """
    import cv2

    want = sorted({int(i) for i in indices if int(i) >= 0})
    if not want:
        return
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {src}")
    pos = 0   # index of the frame the next grab() returns
    try:
        for target in want:
            if target - pos > seek_gap:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                pos = target
            ok = True
            while pos < target:
                ok = cap.grab()
                if not ok:
                    break
                pos += 1
            if not ok:
                return
            ok, frame = cap.read()
            if not ok:
                return
            pos += 1
            yield target, frame
    finally:
        cap.release()


def hfmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def ensure_dirs() -> None:
    for d in (OUTPUT_DIR, SAMPLE_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # quick check: python common.py
    try:
        print("ffmpeg :", ffmpeg())
        print("ffprobe:", ffprobe())
    except FileNotFoundError as e:
        print("ERROR:", e)
        sys.exit(1)
