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
        audio_index: int | None = None, keep_other_audio: bool = False) -> None:
    """keep_other_audio: also copy the ORIGINAL other audio tracks (other
    languages, commentary). They still contain music, so they are off by
    default; when kept they are never flagged default, so players pick the
    cleaned dialogue track."""
    oinfo = probe(original)

    auds = audio_streams(oinfo)
    if not auds:
        raise RuntimeError(f"original has no audio: {original}")
    prim = audio_index if audio_index is not None else _default_index(oinfo)
    lang = (auds[prim].get("tags") or {}).get("language") or "und"

    inputs = ["-i", str(video), "-i", str(clean_audio), "-i", str(original)]
    maps = ["-map", "0:v:0", "-map", "1:a:0"]
    # cleaned dialogue: same language as the source track + DEFAULT, so a
    # player's language preference lands on it, not on a music track
    disp = ["-metadata:s:a:0", f"language={lang}",
            "-disposition:a:0", "default", "-disposition:v:0", "default"]

    n_extra = 0
    if keep_other_audio:
        for i, s in enumerate(auds):
            if i == prim:
                continue
            maps += ["-map", f"2:a:{i}?"]
            n_extra += 1
            maps += ["-metadata:s:a:" + str(n_extra),
                     f"title=Original audio {i + 1} (WITH MUSIC)"]
            disp += [f"-disposition:a:{n_extra}", "0"]
    elif len(auds) > 1:
        print(f"Mux: {len(auds) - 1} other original audio track(s) dropped "
              f"(they contain music; --keep-other-audio to include)")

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
           *disp,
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
    ap.add_argument("--keep-other-audio", action="store_true",
                    help="also copy the original other audio tracks (contain music)")
    args = ap.parse_args()
    mux(Path(args.video), Path(args.audio), Path(args.original), Path(args.output),
        args.audio_index, keep_other_audio=args.keep_other_audio)
    return 0


if __name__ == "__main__":
    sys.exit(main())
