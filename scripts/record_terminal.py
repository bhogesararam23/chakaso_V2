"""Record a real terminal session and render it to an asciicast, a GIF and an MP4.

The documentation's terminal clips are made with this script, so each one is a recording of the command it
shows, not a mock-up. The command runs under a pseudo-terminal. Every chunk of output is stored with the time
it arrived, in asciicast v2 (the asciinema format, playable with ``asciinema play``). The GIF and MP4 are
rendered from that file. Timing is real, with one exception: a frame that would last longer than
``--max-pause`` seconds (default 5) is shortened to it, and the file records that limit in its header.

    python scripts/record_terminal.py --out docs/assets/media/generate \\
        -- ./target/release/chakaso-rs generate --model data/runs/repo-text-gqa/best --prompt "The model"

Needs Pillow; the MP4 needs ffmpeg on PATH.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pty
import re
import select
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
BACKGROUND = (24, 24, 27)
FOREGROUND = (228, 228, 231)
PROMPT = (134, 239, 172)
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def record(command: list[str], cast: Path, width: int, height: int, max_pause: float) -> None:
    """Run ``command`` under a pty and write every output chunk with its arrival time."""
    events: list[tuple[float, str]] = []
    pid, fd = pty.fork()
    if pid == 0:
        os.environ["COLUMNS"] = str(width)
        os.environ["LINES"] = str(height)
        os.execvp(command[0], command)
    started = time.monotonic()
    while True:
        ready, _, _ = select.select([fd], [], [], 0.05)
        if ready:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            events.append((time.monotonic() - started, chunk.decode("utf-8", errors="replace")))
        else:
            finished, _ = os.waitpid(pid, os.WNOHANG)
            if finished:
                break
    header = {
        "version": 2,
        "width": width,
        "height": height,
        "timestamp": int(time.time()),
        "command": shlex.join(command),
        "env": {"TERM": "xterm-256color"},
        "title": "recorded by scripts/record_terminal.py",
        "idle_time_limit": max_pause,
    }
    with cast.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(header) + "\n")
        for at, text in events:
            handle.write(json.dumps([round(at, 4), "o", text]) + "\n")


class Screen:
    """Enough of a terminal for line-oriented output: printable text, newlines, carriage returns."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.lines: list[str] = [""]

    def feed(self, text: str) -> None:
        for char in ANSI.sub("", text).replace("\r\n", "\n"):
            if char == "\n":
                self.lines.append("")
            elif char == "\r":
                self.lines[-1] = ""
            elif char == "\t":
                self.lines[-1] += " " * (4 - len(self.lines[-1]) % 4)
            elif char.isprintable():
                if len(self.lines[-1]) >= self.width:
                    self.lines.append("")
                self.lines[-1] += char

    def visible(self) -> list[str]:
        return self.lines[-self.height :]


def render(
    cast: Path, gif: Path, mp4: Path | None, prompt: str, max_pause: float, scale: int
) -> None:
    raw = cast.read_text(encoding="utf-8").splitlines()
    header = json.loads(raw[0])
    events = [json.loads(line) for line in raw[1:]]
    width, height = header["width"], header["height"]
    font = ImageFont.truetype(FONT_PATH, 14 * scale)
    cell_w = math.ceil(font.getlength("M"))
    cell_h = int(18 * scale)
    pad = 12 * scale
    size = (pad * 2 + cell_w * width, pad * 2 + cell_h * height)

    screen = Screen(width, height)
    if prompt:
        screen.feed(prompt + "\n")
    frames: list[tuple[Image.Image, float]] = []

    def snapshot() -> Image.Image:
        image = Image.new("RGB", size, BACKGROUND)
        draw = ImageDraw.Draw(image)
        for row, line in enumerate(screen.visible()):
            colour = PROMPT if line.startswith("$ ") else FOREGROUND
            draw.text((pad, pad + row * cell_h), line, font=font, fill=colour)
        return image

    if prompt:
        # The prompt line is on screen before any output: show it briefly, as a terminal would.
        frames.append((snapshot(), 0.8))
    # Coalesce output that arrives within one 50 ms frame, as a terminal would display it.
    groups: list[tuple[float, str]] = []
    for at, _, text in events:
        if groups and at - groups[-1][0] < 0.05:
            groups[-1] = (groups[-1][0], groups[-1][1] + text)
        else:
            groups.append((at, text))
    for index, (at, text) in enumerate(groups):
        screen.feed(text)
        following = groups[index + 1][0] if index + 1 < len(groups) else at + 3.0
        frames.append((snapshot(), min(max(following - at, 0.05), max_pause)))
    frames[-1] = (frames[-1][0], 3.0)

    images = [frame for frame, _ in frames]
    durations = [int(seconds * 1000) for _, seconds in frames]
    images[0].save(
        gif, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True
    )

    if mp4 is not None and shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as tmp:
            listing = Path(tmp) / "frames.txt"
            lines = []
            for number, (image, seconds) in enumerate(frames):
                path = Path(tmp) / f"{number:05d}.png"
                image.save(path)
                lines.append(f"file '{path}'\nduration {seconds:.3f}")
            lines.append(f"file '{Path(tmp) / f'{len(frames) - 1:05d}.png'}'")
            listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(listing),
                    "-vf",
                    "fps=20,format=yuv420p",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "28",
                    "-movflags",
                    "+faststart",
                    str(mp4),
                ],
                check=True,
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, required=True, help="path stem: writes .cast, .gif and .mp4"
    )
    parser.add_argument("--width", type=int, default=100)
    parser.add_argument("--height", type=int, default=24)
    parser.add_argument("--max-pause", type=float, default=5.0)
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--no-mp4", action="store_true")
    parser.add_argument("--render-only", action="store_true", help="re-render an existing .cast")
    parser.add_argument(
        "--display", help="command line to show after the prompt (defaults to the command)"
    )
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="draw no prompt line: the recorded command prints its own (as scripts/demo_session.sh does)",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    arguments = parser.parse_args()
    command = arguments.command[1:] if arguments.command[:1] == ["--"] else arguments.command
    cast = arguments.out.with_suffix(".cast")
    cast.parent.mkdir(parents=True, exist_ok=True)
    if not arguments.render_only:
        if not command:
            parser.error("a command to record is required")
        record(command, cast, arguments.width, arguments.height, arguments.max_pause)
    shown = (
        arguments.display or json.loads(cast.read_text(encoding="utf-8").splitlines()[0])["command"]
    )
    render(
        cast,
        arguments.out.with_suffix(".gif"),
        None if arguments.no_mp4 else arguments.out.with_suffix(".mp4"),
        "" if arguments.no_prompt else f"$ {shown}",
        arguments.max_pause,
        arguments.scale,
    )
    for suffix in (".cast", ".gif", ".mp4"):
        path = arguments.out.with_suffix(suffix)
        if path.exists():
            print(f"{path}  {path.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
