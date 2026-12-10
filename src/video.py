"""Trusted CPU decoder. Only selected frames/crops become model observations."""
from __future__ import annotations

import io
import math
import re
from pathlib import Path
import subprocess

from .protocol import FIXED_FUNPLUS_PROTOCOL, InfrastructureError, safe_video_path


class VideoObserver:
    def __init__(self, trial, media_root, scratch_root):
        self.aliases = trial["aliases"]
        self.media_root = Path(media_root)
        self.scratch_root = Path(scratch_root)
        self.scratch_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.serial = 0

    def fixed_overview(self, alias, max_frames):
        """Take the first actual source frame in each /watch sampling bucket."""
        item = self.aliases[alias]
        video = safe_video_path(self.media_root, item["video"])
        duration = item["duration_ms"] / 1000
        rate = min(FIXED_FUNPLUS_PROTOCOL["overview_fps"], max_frames / duration)
        # Uniform sampler adapted from Bradley Bonanno's MIT-licensed
        # claude-video frames.py at 03ceb42f7fa2c4439aca01752118044baabffb8f.
        select = ("select='isnan(prev_selected_t)+"
                  f"gt(floor(t*{rate:.17g}),floor(prev_selected_t*{rate:.17g}))'")
        filters = (select + ",scale=390:844:force_original_aspect_ratio=decrease:flags=lanczos"
                   ",pad=390:844:(ow-iw)/2:(oh-ih)/2,setsar=1,showinfo")
        prefix = f"overview-{alias}"
        command = ["ffmpeg", "-nostdin", "-loglevel", "info", "-threads", "1",
                   "-t", f"{duration:.3f}", "-i", str(video), "-an", "-sn",
                   "-vf", filters, "-fps_mode", "vfr", "-frames:v", str(max_frames),
                   "-threads", "1", "-c:v", "png", str(self.scratch_root / f"{prefix}-%04d.png")]
        try:
            process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                     errors="replace", timeout=30, check=True)
            times = [int(float(value) * 1000) for value in re.findall(r"pts_time:(\S+)", process.stderr)]
        except (OSError, subprocess.SubprocessError, ValueError, OverflowError):
            raise InfrastructureError("observation_failed", stage="observation", dependency="ffmpeg") from None
        paths = sorted(self.scratch_root.glob(f"{prefix}-*.png"))
        if not 1 <= len(paths) == len(times) <= max_frames:
            raise InfrastructureError("observation_result_invalid", stage="observation")
        if any(not 0 <= stamp < item["duration_ms"] for stamp in times):
            raise InfrastructureError("observation_result_invalid", stage="observation")
        for path in paths:
            path.chmod(0o600)
        return [dict(path=str(path.resolve()), time_ms=stamp) for path, stamp in zip(paths, times, strict=True)]

    def __call__(self, alias, times_ms, crop):
        from PIL import Image, ImageOps
        if alias not in self.aliases:
            raise InfrastructureError("video_metadata_invalid", stage="observation")
        item = self.aliases[alias]
        video = safe_video_path(self.media_root, item["video"])
        results = []
        for timestamp in times_ms:
            index = min(timestamp * item["fps_num"] // (1000 * item["fps_den"]), item["frame_count"] - 1)
            command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(video),
                       "-an", "-sn", "-vf", f"select=eq(n\\,{index})", "-fps_mode", "vfr",
                       "-frames:v", "1", "-threads", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1"]
            try:
                process = subprocess.run(command, capture_output=True, timeout=30, check=False)
            except (OSError, subprocess.TimeoutExpired):
                raise InfrastructureError("observation_failed", stage="observation", dependency="ffmpeg") from None
            # FFmpeg errors may contain hidden clip filenames; never relay raw stderr.
            if process.returncode or not process.stdout:
                raise InfrastructureError("observation_failed", stage="observation", dependency="ffmpeg")
            try:
                with Image.open(io.BytesIO(process.stdout)) as decoded:
                    if decoded.size != (item["width"], item["height"]):
                        raise InfrastructureError("video_metadata_invalid", stage="observation")
                    frame = decoded.convert("RGB")
                if crop is not None:
                    width, height = frame.size
                    box = (math.floor(crop[0] * width), math.floor(crop[1] * height),
                           math.ceil(crop[2] * width), math.ceil(crop[3] * height))
                    frame = frame.crop(box)
                # A fixed pixel canvas prevents crops from buying extra pixels.
                frame = ImageOps.pad(frame, (390, 844), method=Image.Resampling.LANCZOS, color=(0, 0, 0))
                target = self.scratch_root / f"observation-{self.serial:04d}.png"
                self.serial += 1
                frame.save(target, format="PNG")
                target.chmod(0o600)
            except InfrastructureError:
                raise
            except Exception:
                raise InfrastructureError("observation_failed", stage="observation", dependency="Pillow") from None
            actual_ms = index * 1000 * item["fps_den"] // item["fps_num"]
            results.append({"path": str(target.resolve()), "time_ms": actual_ms})
        return results
