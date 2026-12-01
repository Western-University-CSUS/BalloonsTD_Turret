import argparse

import pytest
from record_webcam import parse_session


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