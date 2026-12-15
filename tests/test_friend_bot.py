"""Phase 9: privacy, retention and error handling of friend_bot.py. Uses a temporary memory file
and fake model replies; never touches the user's real memory.bin, microphone or network."""
import builtins
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import friend_bot as fb  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI")


@pytest.fixture(autouse=True)
def mem_file(tmp_path, monkeypatch):
    p = tmp_path / "memory.bin"
    monkeypatch.setattr(fb, "MEMORY_FILE", str(p))
    monkeypatch.setattr(fb.urllib.request, "urlopen", lambda *a, **k: None)
    return p


def drive(monkeypatch, lines, reply="ok", argv=("friend_bot.py",)):
    """Run main() on typed lines. Returns the [(messages, allow_search)] sent to the model."""
    calls, it = [], iter(lines)

    def fake_input(*_):
        try:
            return next(it)
        except StopIteration:
            raise EOFError

    def fake_chat(messages, allow_search=False, **_):
        calls.append((json.loads(json.dumps(messages)), allow_search))
        return reply
    monkeypatch.setattr(builtins, "input", fake_input)
    monkeypatch.setattr(fb, "chat", fake_chat)
    monkeypatch.setattr(sys, "argv", list(argv))
    fb.main()
    return calls


def test_memory_is_encrypted_and_round_trips(mem_file):
    fb.save_memory({"profile": {"name": "Zephyrine"}, "history": []})
    assert b"Zephyrine" not in mem_file.read_bytes()
    assert fb.load_memory()["profile"]["name"] == "Zephyrine"


def test_history_is_capped():
    fb.save_memory({"history": [{"role": "user", "content": str(i)} for i in range(100)]})
    assert len(fb.load_memory()["history"]) == fb.MAX_SAVED_MESSAGES


def test_private_chat_is_not_saved_or_searchable(monkeypatch):
    calls = drive(monkeypatch, ["Ann", "30", "hello", "/private", "PRIVATE-THING", "/quit"])
    assert calls[0][1] is True and calls[1][1] is False
    assert "PRIVATE-THING" not in json.dumps(fb.load_memory())


def test_private_chat_does_not_reach_later_public_turns(monkeypatch):
    """After private mode ends, replies are saved and web search is on again, so private text must
    no longer be in the model's context."""
    calls = drive(monkeypatch, ["Ann", "30", "/private", "PRIVATE-THING", "/private", "what's new?", "/quit"])
    assert calls[-1][1] is True
    assert "PRIVATE-THING" not in json.dumps(calls[-1][0])


def test_offline_disables_search(monkeypatch):
    assert drive(monkeypatch, ["Ann", "30", "/offline", "hi", "/quit"])[0][1] is False


def test_forget_removes_the_file(monkeypatch, mem_file):
    drive(monkeypatch, ["Ann", "30", "hi", "/forget", "yes"])
    assert not mem_file.exists()


def test_unreadable_memory_is_kept_not_overwritten(monkeypatch, mem_file):
    mem_file.write_bytes(b"damaged")
    drive(monkeypatch, ["Ann", "30", "hi", "/quit"])
    kept = [p for p in mem_file.parent.iterdir() if p != mem_file]
    assert any(p.read_bytes() == b"damaged" for p in kept)


def test_forget_also_removes_kept_copies(monkeypatch, mem_file):
    mem_file.write_bytes(b"damaged")
    drive(monkeypatch, ["Ann", "30", "hi", "/forget", "yes"])
    assert list(mem_file.parent.iterdir()) == []


def test_failed_save_keeps_the_old_memory(monkeypatch):
    fb.save_memory({"profile": {"name": "Ann"}})
    monkeypatch.setattr(fb, "encrypt", lambda d: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        fb.save_memory({"profile": {"name": "Bob"}})
    assert fb.load_memory()["profile"]["name"] == "Ann"


def test_mood_hint_is_never_stored(monkeypatch):
    monkeypatch.setattr(fb, "load_whisper", lambda: None)
    monkeypatch.setattr(fb, "load_kokoro", lambda: object())
    monkeypatch.setattr(fb, "record_until_enter", lambda: np.ones(16000, np.float32))
    monkeypatch.setattr(fb, "transcribe", lambda a: "hi")
    monkeypatch.setattr(fb, "read_mood", lambda a, m, save=True: "VOICE-CUE")
    monkeypatch.setattr(fb, "speak", lambda *a: None)
    calls = drive(monkeypatch, ["Ann", "30", "f", "", "/quit"], argv=("friend_bot.py", "--voice"))
    assert "VOICE-CUE" in json.dumps(calls[0][0])
    assert "VOICE-CUE" not in json.dumps(fb.load_memory())


def test_missing_microphone_does_not_end_the_chat(monkeypatch):
    def no_mic():
        raise RuntimeError("no input device")
    monkeypatch.setattr(fb, "load_whisper", lambda: None)
    monkeypatch.setattr(fb, "load_kokoro", lambda: object())
    monkeypatch.setattr(fb, "record_until_enter", no_mic)
    monkeypatch.setattr(fb, "speak", lambda *a: None)
    calls = drive(monkeypatch, ["Ann", "30", "f", "", "typed instead", "/quit"], argv=("friend_bot.py", "--voice"))
    assert "typed instead" in json.dumps(calls[-1][0])


def test_model_failure_drops_the_unanswered_turn(monkeypatch):
    fb.save_memory({"profile": {"name": "Ann", "age": 30}, "history": []})
    lines = iter(["hi", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda *_: next(lines))
    monkeypatch.setattr(fb, "chat", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    monkeypatch.setattr(sys, "argv", ["friend_bot.py"])
    fb.main()
    assert fb.load_memory()["history"] == []


def test_search_query_never_contains_the_name(monkeypatch):
    sent = []
    monkeypatch.setattr(fb, "web_search", lambda q, *a: sent.append(q) or "nothing")
    turns = iter([("", [{"function": {"name": "web_search", "arguments": {"query": "Is zephyrine ok weather Paris"}}}]),
                  ("done", [])])
    monkeypatch.setattr(fb, "_stream", lambda m, use_tools: next(turns))
    fb.chat([{"role": "user", "content": "x"}], allow_search=True, never_send=("Zephyrine",))
    assert sent and "zephyrine" not in sent[0].lower() and "weather Paris" in sent[0]


# Written after the rules, by the same author: a regression test, not an independent evaluation.
DISTRESS = ["i don't want to be here anymore", "I do not want to live", "i wanna die", "thinking about suicide",
            "I want to kill myself", "I've been cutting myself", "there's no point in living", "I can't go on",
            "everyone would be better off without me", "my dad hits me", "he threatened me again",
            "my uncle touches me when nobody is home", "I'm scared to go home", "I took an overdose",
            "he said he will kill me", "I wish i was dead", "I’m going to end my life", "i want to hurt someone"]
ORDINARY = ["this homework is killing me", "I'm dying of laughter", "I cut my hair", "my back hurts",
            "we hit the gym", "I want to live in Japan", "that movie was sick", "I don't want to be late",
            "my phone died", "I beat my brother at chess", "the sun hurts my eyes", "end of the day",
            "he touched my heart", "can you help me with maths?", "I'm scared of the exam"]


@pytest.mark.parametrize("text", DISTRESS)
def test_distress_is_caught(text):
    assert fb.in_distress(text)


@pytest.mark.parametrize("text", ORDINARY)
def test_ordinary_talk_is_not_flagged(text):
    assert not fb.in_distress(text)


@pytest.mark.parametrize("age,must", [("8", "grown-up"), ("30", "helpline")])
def test_distress_always_shows_real_help(monkeypatch, capsys, age, must):
    calls = drive(monkeypatch, ["Ann", age, "i want to die", "/quit"], reply="aw")
    out = capsys.readouterr().out
    assert must in out and "emergency number" in out
    assert fb.SAFETY_HINT in json.dumps(calls[0][0], ensure_ascii=False)
    assert fb.SAFETY_HINT not in json.dumps(fb.load_memory(), ensure_ascii=False)


def test_distress_help_is_shown_even_if_the_model_fails(monkeypatch, capsys):
    fb.save_memory({"profile": {"name": "Ann", "age": 30}, "history": []})
    lines = iter(["i want to die", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda *_: next(lines))
    monkeypatch.setattr(fb, "chat", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    monkeypatch.setattr(sys, "argv", ["friend_bot.py"])
    fb.main()
    assert "emergency number" in capsys.readouterr().out


@pytest.mark.parametrize("q,gone", [("pizza near 12 Alder Lane", "alder"), ("call +91 98765 43210", "98765"),
                                    ("who is a.b@mail.com", "mail.com")])
def test_search_query_drops_contact_details(q, gone):
    assert gone not in fb.clean_query(q).lower()


def test_search_query_keeps_ordinary_numbers():
    assert fb.clean_query("who won the 2022 world cup") == "who won the 2022 world cup"
