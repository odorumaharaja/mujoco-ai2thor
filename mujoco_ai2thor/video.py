"""Video recording and export utilities (MP4, GIF, WebP) for mujoco_ai2thor."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

import numpy as np
from PIL import Image


def combine_side_by_side(left_frames: Sequence[np.ndarray], right_frames: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Concatenate two frame sequences horizontally (e.g. FPV + 3PV)."""
    n = min(len(left_frames), len(right_frames))
    return [np.concatenate([left_frames[i], right_frames[i]], axis=1) for i in range(n)]


def save_video(
    frames: Iterable[np.ndarray],
    path: Union[str, Path],
    fps: int = 20,
) -> Path:
    """Save a sequence of RGB uint8 frames as .mp4, .gif, or .webp."""
    frame_list = [np.asarray(f, dtype=np.uint8) for f in frames]
    if not frame_list:
        raise ValueError("No frames to save.")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()

    if ext in (".gif", ".webp"):
        pil_frames = [Image.fromarray(f) for f in frame_list]
        duration_ms = max(1, int(round(1000.0 / fps)))
        pil_frames[0].save(
            out_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
        )
        return out_path

    # Default to MP4/MOV/etc. via imageio-ffmpeg
    import imageio.v2 as imageio

    with imageio.get_writer(str(out_path), fps=fps, codec="libx264", macro_block_size=1) as writer:
        for frame in frame_list:
            writer.append_data(frame)
    return out_path
