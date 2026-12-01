import argparse
import io
import queue

import pytest
from record_webcam import parse_session, writer_loop


@pytest.mark.parametrize("text", ["20261130_lab_1", "20261130_room-2_10"])
def test_parse_session_accepts_valid_ids(text):
    assert parse_session(text) == text


@pytest.mark.parametrize("text", [
    "20261130_skipN", "2030_lab_1", "20261130_1_lab", 
    "", "20261130_Lab_1", "20261130_lab_0", "20261130_lab/1"
    ])
def test_parse_session_rejects_bad_ids(text):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_session(text)


class FakeWriter:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)


def test_writer_loop_saves_frames_and_timestamps_in_order():
    q = queue.Queue()
    q.put((0, 1.5, "frame a"))
    q.put((1, 2.0, "frame b"))
    q.put(None)
    out = FakeWriter()
    csv_file = io.StringIO()

    writer_loop(q, out, csv_file)

    assert out.frames == ["frame a", "frame b"]
    assert csv_file.getvalue() == "0,1.500000\n1,2.000000\n"