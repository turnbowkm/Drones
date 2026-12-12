"""Download a YouTube video and convert it to a file the TinyTV 2 can play.

TinyTV 2 format: AVI container, MJPEG video at 216x135, 24 fps,
mono unsigned 8-bit PCM audio at 10 kHz.

Requirements (Windows):
    winget install Gyan.FFmpeg
    winget install Python.Python.3.12
    py -m pip install -U yt-dlp

Usage:
    py tinytv_download.py "https://www.youtube.com/watch?v=ruWCZMCBTm4"
    py tinytv_download.py URL -o C:\\Users\\Kevin\\Desktop\\tinytv

Copy the resulting .avi into the TinyTV 2's storage (connect it over USB;
it shows up as a drive).
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

WIDTH, HEIGHT, FPS = 216, 135, 24


def require(tool: str) -> str:
    path = shutil.which(tool)
    if not path:
        sys.exit(
            f"'{tool}' was not found on PATH. Install it "
            "(winget install Gyan.FFmpeg) and open a new terminal."
        )
    return path


def download(url: str, workdir: Path) -> Path:
    try:
        import yt_dlp
    except ImportError:
        sys.exit("yt-dlp is not installed. Run: py -m pip install -U yt-dlp")

    opts = {
        # Small source is plenty for a 216x135 screen.
        "format": "bv*[height<=480]+ba/b[height<=480]/b",
        "outtmpl": str(workdir / "%(title).80B.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "restrictfilenames": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info))
    if not path.exists():  # merged output may have a different extension
        matches = list(workdir.glob(path.stem + ".*"))
        if not matches:
            sys.exit("Download finished but the file could not be found.")
        path = matches[0]
    return path


def convert(src: Path, dst: Path, crop: bool) -> None:
    ffmpeg = require("ffmpeg")
    if crop:  # fill the screen, trimming the edges
        vf = (f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
              f"crop={WIDTH}:{HEIGHT}")
    else:  # fit the whole picture, black bars if needed
        vf = (f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
              f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2")
    cmd = [
        ffmpeg, "-y", "-i", str(src),
        "-r", str(FPS),
        "-vf", vf + ",setsar=1",
        "-c:v", "mjpeg", "-q:v", "4", "-pix_fmt", "yuvj422p",
        "-c:a", "pcm_u8", "-ar", "10000", "-ac", "1",
        str(dst),
    ]
    print("Converting:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="YouTube URL or a local video file")
    p.add_argument("-o", "--outdir", default=".", help="output folder")
    p.add_argument("--crop", action="store_true",
                   help="crop to fill the screen instead of letterboxing")
    p.add_argument("--keep", action="store_true",
                   help="keep the downloaded original next to the .avi")
    args = p.parse_args()

    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    require("ffmpeg")

    with tempfile.TemporaryDirectory() as tmp:
        local = Path(args.source)
        if local.is_file():
            src = local
        else:
            print("Downloading", args.source)
            src = download(args.source, Path(tmp))
            if args.keep:
                src = Path(shutil.copy2(src, outdir / src.name))
        dst = outdir / (src.stem + "_tinytv.avi")
        convert(src, dst, args.crop)

    print(f"\nDone: {dst}\nCopy it onto the TinyTV 2 over USB.")


if __name__ == "__main__":
    main()
