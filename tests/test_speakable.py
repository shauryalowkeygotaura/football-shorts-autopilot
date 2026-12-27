"""Four daily runs died on one character the voice refuses. Nothing the writer returns may do that again."""
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paralang import orpheus  # noqa: E402

import pipeline  # noqa: E402
from modules import scriptwriter, topics  # noqa: E402

BAD = "Under Ferguson\u2019s tutelage, a \u20ac94\u202fmillion world\u2011class deal \u2192 done"


def test_script_text_is_always_speakable():
    assert not orpheus.speakable(BAD)
    beat = scriptwriter._parse_script(json.dumps({"beats": [{"narration": BAD, "visual": "Ronaldo"}]}), "t").beats[0]
    assert orpheus.speakable(beat.narration)
    assert "94 million euros world-class deal" in beat.narration


def test_an_old_checkpoint_is_repaired(tmp_path, monkeypatch):
    f = tmp_path / "inflight.json"
    f.write_text(json.dumps({"topic": dataclasses.asdict(topics.Topic(title="T never used", source="seed")),
                             "script": {"title_working": "T", "beats": [{"narration": BAD, "visual": "x", "shortable": True}]}}), encoding="utf-8")
    monkeypatch.setattr(pipeline, "CHECKPOINT", f)
    _, script = pipeline._resume()
    assert orpheus.speakable(script.beats[0].narration)


def test_quiz_videos_are_not_topics():
    assert topics._JUNK.search("Guess the Secret World Cup Footballer ft Gerard Pique!")
    assert not topics._JUNK.search("The stolen Jules Rimet trophy heist")
