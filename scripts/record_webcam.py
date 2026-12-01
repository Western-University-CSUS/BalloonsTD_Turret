import argparse
import os
import queue
import re
import sys
import threading
import time

import cv2

from pinpoint.camera import (
    CameraError,
    FpsCounter,
    add_camera_args,
    describe_camera,
    frame_size,
    measure_fps,
    open_camera,
)


def parse_session(text: str) -> str:
    """Validate session id matches form YYYYMMDD_room_n"""
    if re.fullmatch(r"[0-9]{8}_[a-z0-9-]+_[1-9][0-9]*", text) is None:
        raise argparse.ArgumentTypeError(
            f"expected YYYYMMDD_room_n as session id, got {text!r}"
        )
    return text


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record webcam footage to an mp4 file.")
    add_camera_args(parser)
    parser.set_defaults(size=(1280, 720))
    parser.add_argument("--out-dir", default="footage", help="output folder (default footage)")
    parser.add_argument("--session", required=True, type=parse_session,
                        metavar="YYYYMMDD_room_n", help="session id")
    return parser.parse_args(argv)


def writer_loop(q: queue.Queue, out: cv2.VideoWriter, csv_file) -> None:
    while (item := q.get()) is not None:
        index, t_capture, frame = item
        out.write(frame)
        csv_file.write(f"{index},{t_capture:.6f}\n")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    video_path = os.path.join(args.out_dir, f"{args.session}.mp4")
    csv_path = os.path.join(args.out_dir, f"{args.session}_timestamps.csv")
    for path in (video_path, csv_path):
        if os.path.exists(path):
            print(f"{path} already exists, use a different session id", file=sys.stderr)
            return 1

    cap = None
    out = None
    csv_file = None
    writer = None
    max_wait_in_frames = 60  # Caps the queue size
    q = queue.Queue(maxsize=max_wait_in_frames)
    dropped = 0
    try:
        cap = open_camera(args.camera, args.size, fourcc="MJPG")
        fps = measure_fps(cap, frames=60, warmup=30)
        print(describe_camera(cap, fps))
        width, height = frame_size(cap)

        os.makedirs(args.out_dir, exist_ok=True)
        out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not out.isOpened():
            print(f"Could not open video writer for {video_path}", file=sys.stderr)
            return 1
        csv_file = open(csv_path, "w", newline="")
        csv_file.write("frame_index,t_capture\n")
        writer = threading.Thread(target=writer_loop, args=(q, out, csv_file))
        writer.start()
        print(f"Recording to {video_path}")

        counter = FpsCounter()
        frame_index = 0
        while True:
            ok, frame = cap.read()
            t_capture = time.monotonic()
            if not ok:
                print("Failed to read a frame from the camera", file=sys.stderr)
                return 1
            if not writer.is_alive():
                print("Writer thread stopped, recording is incomplete", file=sys.stderr)
                return 1
            try:
                q.put_nowait((frame_index, t_capture, frame))
                frame_index += 1
            except queue.Full:
                dropped += 1

            counter.tick()
            display = frame.copy()
            cv2.putText(
                display, counter.text, (width - 80, height - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 250, 0),
            )
            cv2.putText(
                display, "Press q to quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100),
            )
            cv2.imshow("Test", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return 0
    except CameraError as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        if writer is not None:
            while writer.is_alive():
                try:
                    q.put(None, timeout=0.5)
                    break
                except queue.Full:
                    pass
            writer.join()
        if cap is not None:
            cap.release()
        if out is not None:
            out.release()
        if csv_file is not None:
            csv_file.close()
        if dropped > 0:
            print(f"Warning: dropped {dropped} frames, please re-record", file=sys.stderr)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
