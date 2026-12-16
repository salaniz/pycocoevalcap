import os
import re
from unittest.mock import patch

from tokenizer.ptbtokenizer import PTBTokenizer


def _fake_ptb_popen(captured_inputs):
    """Return a Popen replacement that simulates PTBTokenizer -preserveLines."""

    class FakePopen:
        def __init__(self, cmd, cwd=None, stdout=None, stderr=None):
            tmp_path = os.path.join(cwd, cmd[-1])
            with open(tmp_path, "rb") as f:
                raw = f.read().decode("utf-8")
            captured_inputs.append(raw)

            # Simulate Stanford PTBTokenizer -preserveLines -lowerCase:
            # any CR, LF, CRLF, or Unicode line break starts a new output line.
            lines = re.split(r"\r\n|[\r\n\x0b\x0c\x85\u2028\u2029]", raw)
            tokenized = []
            for line in lines:
                s = line.strip().lower()
                s = re.sub(r"([.,!?])", r" \1", s)
                s = " ".join(s.split())
                tokenized.append(s)
            self._stdout = ("\n".join(tokenized) + "\n").encode("utf-8")

        def communicate(self, input=None):
            return (self._stdout, None)

    return FakePopen


def test_tokenize_strips_carriage_returns_and_preserves_image_pairing():
    caps = [
        "A cat sits on a mat.",
        "A man rides a bike.",
        "Two kids play ball.",
    ]
    expected_rest = {
        2: ["a cat sits on a mat"],
        3: ["a man rides a bike"],
        4: ["two kids play ball"],
    }

    for first in [
        "A dog runs on the grass.\r\n",
        "A dog\rruns on the grass.",
        "A dog\r\nruns on the grass.",
        "A dog\nruns on the grass.",
        "A dog\u2028runs on the grass.",
    ]:
        data = {
            i + 1: [{"caption": c}]
            for i, c in enumerate([first] + caps)
        }
        captured = []
        with patch(
            "tokenizer.ptbtokenizer.subprocess.Popen",
            side_effect=_fake_ptb_popen(captured),
        ):
            result = PTBTokenizer(verbose=False).tokenize(data)

        assert len(captured) == 1
        assert "\r" not in captured[0]
        assert len(captured[0].split("\n")) == 4
        assert {k: result[k] for k in expected_rest} == expected_rest
        assert result[1] == ["a dog runs on the grass"]


def test_tokenize_multiple_captions_per_image_with_crlf_and_empty():
    data = {
        1: [
            {"caption": "First\r\ncaption."},
            {"caption": "Second\rcaption."},
        ],
        2: [
            {"caption": ""},
            {"caption": "Third caption."},
        ],
    }
    captured = []
    with patch(
        "tokenizer.ptbtokenizer.subprocess.Popen",
        side_effect=_fake_ptb_popen(captured),
    ):
        result = PTBTokenizer(verbose=False).tokenize(data)

    assert len(captured) == 1
    assert "\r" not in captured[0]
    assert result == {
        1: ["first caption", "second caption"],
        2: ["", "third caption"],
    }
