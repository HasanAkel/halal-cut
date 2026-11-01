"""Compose the controlled discrimination-proof clip:
4 full-frame portraits (Man, Woman, Man, Woman), 3 s each, TTS narration.
Expected pipeline result: man tracks -> skipped/unblurred; woman tracks ->
voted Woman -> blurred."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from common import OUTPUT_DIR, WORKSPACE, ffmpeg

DS = WORKSPACE / "models" / "deepface-master" / "tests" / "unit" / "dataset"
OUT = OUTPUT_DIR / "proof"
FACES = [("img16.jpg", "man1"), ("img7.jpg", "woman1"),
         ("img24.jpg", "man2"), ("img49.jpg", "woman2")]


def make_tts(path: Path) -> None:
    lines = ("Now a man appears on screen. Now, a woman appears on screen. "
             "Here is another man. And finally, another woman.")
    ps = f'''
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SetOutputToWaveFile("{path}", [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(48000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono))
$s.Rate = -1
$s.Speak("{lines}")
$s.Dispose()
'''
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tts = OUT / "narration.wav"
    if not tts.is_file():
        make_tts(tts)

    clips = []
    for i, (img, _) in enumerate(FACES):
        clips.append(
            f"[{i}:v]scale=640:480:force_original_aspect_ratio=decrease,"
            f"pad=640:480:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24[v{i}]"
        )
    fc = ";".join(clips) + ";[v0][v1][v2][v3]concat=n=4:v=1:a=0[v]"

    cmd = [str(ffmpeg()), "-y", "-v", "error"]
    for img, _ in FACES:
        cmd += ["-loop", "1", "-t", "3", "-i", str(DS / img)]
    cmd += ["-i", str(tts), "-filter_complex", fc,
            "-map", "[v]", "-map", "4:a",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(OUT / "proof_clip.mp4")]
    subprocess.run(cmd, check=True)
    print(f"wrote {OUT / 'proof_clip.mp4'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
