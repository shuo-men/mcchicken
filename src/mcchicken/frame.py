import argparse
from pathlib import Path

import cv2


def write_frames(
    vidcap: cv2.VideoCapture, out: cv2.VideoWriter, fps: int, second: int
) -> None:
    """Write one frame every `second` seconds from vidcap to out."""
    counter = 0
    while True:
        success, frame = vidcap.read()
        if not success:  # past the last frame: frame is None, nothing to write
            break
        if counter % (second * fps) == 0:
            out.write(frame)
        counter += 1


def output_path(video: Path) -> Path:
    """Path of the sampled .avi next to `video` (20201017_0700.mp4 -> 20201017_0700.avi)."""
    output = video.with_suffix(".avi")
    if output == video:
        raise ValueError(f"{video} is already an .avi: writing would overwrite it")
    return output


def extract_frames(video: Path, second: int = 20, out_fps: int = 2) -> Path:
    """Sample `video` every `second` seconds into an MJPG .avi; return its path."""
    output = output_path(video)
    vidcap = cv2.VideoCapture(str(video))
    if not vidcap.isOpened():  # OpenCV does not raise; it reports fps and size as -1
        raise FileNotFoundError(f"cannot open video {video}")
    fps = int(vidcap.get(cv2.CAP_PROP_FPS))
    frame_width = int(vidcap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(vidcap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output = Path(
        str(video).strip("mp4") + "avi"
    )  # TODO: strip() removes characters, not the suffix
    out = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"MJPG"),
        out_fps,
        (frame_width, frame_height),
    )
    write_frames(vidcap, out, fps, second)

    vidcap.release()
    out.release()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Keep one frame every N seconds of a video"
    )
    parser.add_argument("videos", nargs="+", type=Path, help="e.g. 20201017_0700.mp4")
    parser.add_argument(
        "--second", type=int, default=20, help="seconds between kept frames"
    )
    parser.add_argument(
        "--out-fps", type=int, default=2, help="frame rate of the output .avi"
    )
    args = parser.parse_args()

    for video in args.videos:
        print(f"{video} -> {extract_frames(video, args.second, args.out_fps)}")


if __name__ == "__main__":
    main()
