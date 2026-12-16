"""Prepare phone clips for ViSAudio and make their mirrored copies.

    python -m mirror.prep clips/raw clips/prepared

For every video in clips/raw this writes clips/prepared/<name>.mp4 and
<name>_flip.mp4: H.264, yuv420p, no audio, 720p, trimmed to DURATION seconds.

Why re-encode: ViSAudio decodes with ffmpeg -noautorotate, which ignores the
rotation tag phones write. A portrait clip would be read sideways, and
left/right would become up/down. Re-encoding here applies the rotation to the
pixels, so what you see is what the model sees.

The flipped copies are for listening and the demo. The experiment itself flips
the frame tensors inside mirror.guidance, so both versions get identical
decoding and resizing.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

DURATION = 8.0
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(json.loads(out.stdout)["format"]["duration"])


def encode(src: Path, dst: Path, hflip: bool = False, duration: float = DURATION) -> None:
    vf = "scale=-2:720"  # autorotate is ffmpeg's default and is applied before this
    if hflip:
        vf = "hflip," + vf
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-t", str(duration),
         "-vf", vf, "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
         "-r", "25", "-movflags", "+faststart", str(dst)],
        check=True,
    )


def main(raw_dir: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for src in sorted(Path(raw_dir).iterdir()):
        if src.suffix.lower() not in VIDEO_EXTS:
            continue
        length = probe_duration(src)
        if length < DURATION:
            print(f"SKIP {src.name}: {length:.1f}s is shorter than {DURATION}s")
            continue
        name = src.stem.lower().replace(" ", "_")
        encode(src, out / f"{name}.mp4")
        encode(src, out / f"{name}_flip.mp4", hflip=True)
        print(f"ok   {src.name} -> {name}.mp4, {name}_flip.mp4")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
