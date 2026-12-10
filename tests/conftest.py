import subprocess
from pathlib import Path


def make_video(path: Path, duration: int = 90, cuts: bool = False) -> None:
    """Synthetic test video: quiet tone, then a loud burst from 40s to 55s, then quiet again.

    testsrc2 has no scene cuts. With cuts=True the picture is testsrc2, then smptebars from about
    a third in, then testsrc2 again from about two thirds, so there are two hard cuts. They're off
    whole seconds (29.6s and 59.4s for 90s) on purpose, so a cut time that loses its decimals
    somewhere shows. The audio is the same either way."""
    audio = (f"aevalsrc='0.02*sin(2*PI*220*t) + if(between(t,40,55), 0.8*sin(2*PI*660*t), 0)'"
             f":s=44100:d={duration}")
    if cuts:
        # on the 0.2s grid of the scene scan's 5 fps copy, so the scan finds them exactly here
        a, b = round(duration * 0.33 * 5) / 5, round(duration * 0.66 * 5) / 5
        video = ["-f", "lavfi", "-i", f"testsrc2=s=640x360:r=30:d={a:g}",
                 "-f", "lavfi", "-i", f"smptebars=s=640x360:r=30:d={b - a:g}",
                 "-f", "lavfi", "-i", f"testsrc2=s=640x360:r=30:d={duration - b:g}"]
        audio_in = 3
        mapping = ["-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1[v]", "-map", "[v]", "-map", f"{audio_in}:a"]
    else:
        video = ["-f", "lavfi", "-i", f"testsrc2=s=640x360:r=30:d={duration}"]
        mapping = []
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", *video, "-f", "lavfi", "-i", audio, *mapping,
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )
