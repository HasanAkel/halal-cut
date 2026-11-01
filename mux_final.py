"""Final mux: blurred video + cleaned dialogue + original subs/other audio.

ffmpeg command:
  -i  blurred_video.(mkv|mp4)   <- re-encoded video from video_blur
  -i  clean_audio.m4a           <- AAC dialogue track from audio_clean
  -i  original movie            <- for subtitles, chapters, extra audio, attachments

Mapping:
  video            -> from input 0 (already final; copy)
  primary audio    -> from input 1 (cleaned AAC)
  other audio      -> copied unprocessed from the original
  subtitles        -> copied from the original (text subs srt/ass/mov_text;
                      bitmap subs like PGS may be dropped by the mov/mp4
                      container - that's why the final file is .mkv)
  chapters         -> copied from the original
  attachments      -> fonts from the original (helps ASS subs render)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common import audio_streams, ffmpeg, probe, run


def mux(video: Path, clean_audio: Path, original: Path, out: Path,
        audio_index: int | None = None) -> None:
    vinfo = probe(video)
    oinfo = probe(original)

    auds = audio_streams(oinfo)
    if not auds:
        raise RuntimeError(f"original has no audio: {original}")
    prim = audio_index if audio_index is not None else _default_index(oinfo)

    inputs = ["-i", str(video), "-i", str(clean_audio), "-i", str(original)]
    maps = ["-map", "0:v:0", "-map", "1:a:0"]

    n_extra = 0
    for i, s in enumerate(auds):
        if i == prim:
            continue
        maps += ["-map", f"2:a:{i}?"]
        n_extra += 1
        maps += ["-metadata:s:a:" + str(n_extra), f"title=Original audio {i + 1}"]

    n_subs = 0
    for s in oinfo.get("streams", []):
        if s.get("codec_type") == "subtitle":
            maps += ["-map", f"2:s:{n_subs}?"]
            n_subs += 1
    # attachments (fonts for styled subs)
    maps += ["-map", "2:t?"]

    cmd = [str(ffmpeg()), "-y", "-v", "error", *inputs, *maps,
           "-map_chapters", "2",
           "-c", "copy",          # everything is already encoded (video re-encoded
                                  # in stage 2, dialogue re-encoded in stage 1);
                                  # subs/attachments/extra audio pass through as-is
           "-metadata:s:a:0", "title=Dialogue (music removed)",
           "-max_interleave_delta", "100M",
           str(out)]
    run(cmd)
    print(f"Muxed -> {out}")


def _default_index(oinfo: dict) -> int:
    auds = audio_streams(oinfo)
    for i, s in enumerate(auds):
        if s.get("disposition", {}).get("default"):
            return i
    return max(range(len(auds)), key=lambda i: auds[i].get("channels", 0))


def main() -> int:
    ap = argparse.ArgumentParser(description="Halal Cut final mux")
    ap.add_argument("--video", required=True, help="blurred video from video_blur")
    ap.add_argument("--audio", required=True, help="cleaned audio m4a")
    ap.add_argument("--original", required=True, help="original movie (subs/chapters/extra audio)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--audio-index", type=int, default=None)
    args = ap.parse_args()
    mux(Path(args.video), Path(args.audio), Path(args.original), Path(args.output),
        args.audio_index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
