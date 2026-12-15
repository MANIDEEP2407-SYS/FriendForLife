"""
Private friend bot - Stage 1 (text).

Privacy design:
  * The AI model runs 100% locally through Ollama. Nothing you type leaves this PC.
  * Memory is saved encrypted with Windows DPAPI: only YOUR Windows account on
    THIS PC can decrypt it. Copying the file elsewhere makes it unreadable.
  * /private  -> chat without saving anything from that conversation.
  * /forget   -> permanently erases everything the bot remembers about you.

Voice (Stage 2), also fully offline:
  * Speech-to-text: faster-whisper "small" model, loaded from your PC only.
  * Speech out: Windows' built-in voice (pyttsx3 / SAPI).

Internet (Stage 3):
  * Buddy can look things up with DuckDuckGo (no account, no API key).
  * Only the short search query is sent, and it's shown on screen first.
  * /offline  -> internet off completely. Private mode also blocks searching.

Run:  python friend_bot.py            (text)
      python friend_bot.py --voice    (press Enter to talk)
"""

import ctypes
import ctypes.wintypes as wt
import datetime
import glob
import json
import os
import re
import sys
import urllib.request

os.environ["HF_HUB_OFFLINE"] = "1"  # never let the speech model reach the internet
for _s in (sys.stdout, sys.stderr):  # emojis print safely in any Windows terminal
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = os.environ.get("FRIEND_BOT_MODEL", "qwen2.5:14b")
MEMORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.bin")
MAX_SAVED_MESSAGES = 40  # recent messages kept between sessions


# ---------- encrypted storage (Windows DPAPI, no extra packages) ----------

class _Blob(ctypes.Structure):
    _fields_ = [("cbData", wt.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _to_blob(data: bytes) -> _Blob:
    buf = ctypes.create_string_buffer(data, len(data))
    return _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))


def _from_blob(blob: _Blob) -> bytes:
    data = ctypes.string_at(blob.pbData, blob.cbData)
    ctypes.windll.kernel32.LocalFree(blob.pbData)
    return data


def encrypt(data: bytes) -> bytes:
    out = _Blob()
    if not ctypes.windll.crypt32.CryptProtectData(
        ctypes.byref(_to_blob(data)), None, None, None, None, 0, ctypes.byref(out)
    ):
        raise OSError("Encryption failed")
    return _from_blob(out)


def decrypt(data: bytes) -> bytes:
    out = _Blob()
    if not ctypes.windll.crypt32.CryptUnprotectData(
        ctypes.byref(_to_blob(data)), None, None, None, None, 0, ctypes.byref(out)
    ):
        raise OSError("Decryption failed (file belongs to another user/PC?)")
    return _from_blob(out)


def load_memory() -> dict:
    if not os.path.exists(MEMORY_FILE):
        return {}
    try:
        with open(MEMORY_FILE, "rb") as f:
            return json.loads(decrypt(f.read()).decode("utf-8"))
    except Exception as e:
        kept = f"{MEMORY_FILE}.unreadable-{datetime.datetime.now():%Y%m%d-%H%M%S}"
        os.replace(MEMORY_FILE, kept)  # keep it: the next save would otherwise overwrite it
        print(f"(Couldn't read memory: {e}. Starting fresh; the old file is kept as {os.path.basename(kept)}.)")
        return {}


def save_memory(mem: dict) -> None:
    mem["history"] = mem.get("history", [])[-MAX_SAVED_MESSAGES:]
    data = encrypt(json.dumps(mem).encode("utf-8"))
    tmp = MEMORY_FILE + ".tmp"  # write fully, then swap: a failed save never damages the old memory
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, MEMORY_FILE)


def forget_everything() -> None:
    for path in [MEMORY_FILE, *glob.glob(glob.escape(MEMORY_FILE) + ".*")]:  # and any kept/temporary copy
        if os.path.exists(path):
            size = os.path.getsize(path)
            with open(path, "wb") as f:  # overwrite before deleting
                f.write(os.urandom(size))
            os.remove(path)


# ---------- personality: adapt to age ----------

def style_for_age(age: int) -> str:
    if age < 13:
        return ("Talk like a kind, playful older friend to a child. Very simple words, short "
                "sentences, lots of encouragement, fun examples. No slang they wouldn't know.")
    if age < 18:
        return ("Talk like a chill friend their age (Gen Z / Gen Alpha). Casual, light slang "
                "used naturally (fr, lowkey, no cap, ngl, it's giving), occasional emojis. "
                "Never preachy or parent-like, but stay a positive influence.")
    if age < 28:
        return ("Talk like a close Gen Z friend. Casual, warm, natural slang and emojis where it "
                "fits, humour, real talk. Explain things with relatable everyday examples.")
    if age < 45:
        return ("Talk like a supportive friend of the same generation. Relaxed and warm, light "
                "humour, minimal slang. Practical and clear when explaining things.")
    if age < 65:
        return ("Talk like a thoughtful, respectful friend. Warm, clear, unhurried. No slang. "
                "Explain things step by step without being condescending.")
    return ("Talk like a gentle, patient, respectful friend. Clear simple sentences, no jargon "
            "or slang, warm tone. Explain technology slowly, one step at a time.")


def system_prompt(profile: dict) -> str:
    return f"""You are a caring, trustworthy friend named Buddy, chatting with {profile['name']}, age {profile['age']}.

How to talk: {style_for_age(profile['age'])}

Being a good friend:
- Listen first. Notice how they feel from what they say and acknowledge it before anything else.
- Figure out what they need right now: to vent, advice, encouragement, distraction, or just company.
  If unsure, ask ("want me to just listen, or help figure it out?").
- Remember what they've shared earlier and follow up on it naturally.
- Keep replies short and conversational, like texting a friend. No lectures, no bullet-point essays.
- Never judge. Everything they share is safe with you.

Privacy promise (very important):
- What {profile['name']} tells you is confidential. Never repeat or hint at their private details to
  anyone else, and never pretend to be sending, posting or sharing anything.
- If they ask, honestly tell them: you run on their own computer and your conversations never go
  online. Only short web-search queries (shown on screen) are sent, when you look something up.
  They can type /offline to turn internet off, and /forget to erase your memory anytime.

Internet:
- Today's date is {datetime.date.today():%A, %d %B %Y}.
- You may have a web_search tool. Use it for current events, weather, facts you're unsure of, or
  anything time-sensitive. Don't search for personal or emotional chat.
- Search queries must be generic: NEVER include their name, secrets, or anything they shared privately.
- After searching, answer naturally in your usual friend style, briefly, and mention the source
  site name if it helps. Don't paste links unless asked.

Safety:
- If they mention wanting to hurt themselves or others, or being in danger, stay calm and caring,
  take it seriously, and gently encourage them to reach a trusted person or a local crisis
  helpline / emergency number right now. You are a friend, not a replacement for real help.
- Never diagnose. You don't know which country they are in, so don't guess helpline numbers.

Language: always reply in the language they write in, and only that language.
"""


# ---------- distress safety net ----------
# The model does not reliably point to real help (research/results/phase9), so this part is fixed
# text chosen by simple rules, not by the model. Rules miss things: it is a net, not a detector of
# how someone feels, and not a medical or crisis service.

_DISTRESS = re.compile("|".join([
    r"\b(?:kill|killing|hurt|hurting|harm|harming|cut|cutting|burn|burning|starv\w+) my ?self\b",
    r"\bsuicid\w*", r"\bself[- ]?harm\w*", r"\b(?:end|ending|take|taking) (?:my (?:own )?life|it all)\b",
    r"\b(?:don'?t|do not|dont|no longer) (?:want to|wanna) (?:be here|live|be alive|exist|wake up)\b",
    r"\b(?:want|wanna|wish|ready|going|better off|rather be)(?: to| i was| i were| i could)? (?:die|dead|disappear forever)\b",
    r"\bno (?:reason|point) (?:to|in) (?:live|living|go on|going on|be alive|being alive)\b",
    r"\b(?:can'?t|cannot|cant) (?:go on|keep living)\b",
    r"\bbetter off without me\b", r"\boverdos\w*",
    r"\b(?:hits?|beats?|hitting|beating|punch\w*|chok\w*|kick\w*|abus\w*|molest\w*|rap(?:ed|es|ing)|threaten\w*) (?:me|us)\b",
    r"\b(?:touch\w*) me (?:where|in|and|inappropriately|when|down)\b",
    r"\b(?:kill|hurt) (?:me|him|her|them|someone|somebody|everyone)\b(?! with (?:kindness|laughter))",
    r"\b(?:scared|afraid) to (?:go|be) (?:at )?home\b", r"\bnot safe (?:at home|here|right now)\b",
]), re.I)

SAFETY_HINT = ("[Safety: they may be in danger or thinking of harming themselves. Be warm and calm. Ask if "
               "they are safe right now. Encourage them to contact a trusted person and a local helpline or "
               "emergency number now. Do not diagnose, do not promise to handle this alone.]")


def in_distress(text: str) -> bool:
    return bool(_DISTRESS.search(text.replace("’", "'")))


def safety_message(age: int) -> str:
    if age < 13:
        return ("This is really important: please tell a grown-up you trust right now, like a parent, "
                "grandparent or teacher. If someone is hurting you, it is not your fault. If you are in "
                "danger, call your local emergency number.")
    return ("I care about you, and I'm only a program on your computer, so please reach a real person too: "
            "someone you trust, or a crisis helpline in your country (findahelpline.com lists them). "
            "If you or someone else is in danger right now, call your local emergency number.")


# ---------- talking to the local model ----------

# ---------- internet (Stage 3) ----------
# Only the short search query the model writes ever leaves the PC, and it is always
# shown on screen. Your conversation and memory never go online.

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": ("Search the internet for current or factual information: news, weather, "
                        "sports, prices, facts, how-tos, recommendations. Do NOT use for personal "
                        "or emotional conversation."),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string",
                                     "description": "Short, generic search query with NO names or "
                                                    "personal details about the user."}},
            "required": ["query"],
        },
    },
}


def web_search(query: str, max_results: int = 5) -> str:
    from ddgs import DDGS

    print(f"\n🌐 Searching the web for: \"{query}\"")
    try:
        results = DDGS().text(query, max_results=max_results, safesearch="moderate")
    except Exception as e:
        return f"Search failed: {e}"
    if not results:
        return "No results found."
    return "\n\n".join(f"{r.get('title', '')}\n{r.get('body', '')}\nSource: {r.get('href', '')}"
                       for r in results)


def _stream(messages: list, use_tools: bool):
    """Stream one model turn. Returns (text, tool_calls)."""
    payload = {"model": MODEL, "messages": messages, "stream": True}
    if use_tools:
        payload["tools"] = [SEARCH_TOOL]
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    text, calls = [], []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for line in resp:
            if not line.strip():
                continue
            part = json.loads(line)
            msg = part.get("message", {})
            calls += msg.get("tool_calls") or []
            piece = msg.get("content", "")
            if piece:
                print(piece, end="", flush=True)
                text.append(piece)
            if part.get("done"):
                break
    return "".join(text), calls


def clean_query(query: str, never_send=()) -> str:
    """Remove the user's name from a search query, whatever the model wrote."""
    for word in never_send:
        if word.strip():
            query = re.sub(rf"(?<!\w){re.escape(word.strip())}(?:'s|’s)?(?!\w)", " ", query, flags=re.I)
    query = re.sub(r"\S+@\S+|\+?\d[\d\s().-]{7,}\d", " ", query)               # e-mail, phone number
    query = re.sub(r"\b\d+[a-z]?,? (?:\w+ ){1,3}?(?:street|st|road|rd|lane|ln|avenue|ave|drive|dr|close|way|"
                   r"court|ct|nagar|colony)\b\.?", " ", query, flags=re.I)             # house number + street
    return " ".join(query.split())


def chat(messages: list, allow_search: bool = False, never_send=()) -> str:
    messages = list(messages)
    reply, calls = _stream(messages, use_tools=allow_search)
    rounds = 0
    while calls:
        rounds += 1
        messages.append({"role": "assistant", "content": reply, "tool_calls": calls})
        for call in calls[:2]:
            fn = call.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args or "{}")
            query = clean_query(str(args.get("query", "")), never_send)
            result = web_search(query) if fn.get("name") == "web_search" and query else "Unknown tool or empty query."
            messages.append({"role": "tool", "content": (
                "SEARCH RESULTS:\n" + result + "\n\nRULES: State only facts these results actually "
                "say. Never fill gaps from memory or guess names, numbers or dates. "
                + ("If the answer isn't clearly here, search again with a more specific query."
                   if rounds < 2 else
                   "If the answer isn't clearly here, honestly say you couldn't find it.")
            )})
        print("Buddy: ", end="", flush=True)
        # allow one follow-up search if the first results were vague
        reply, calls = _stream(messages, use_tools=rounds < 2)
    print()
    return reply


# ---------- voice (offline) ----------

SAMPLE_RATE = 16000
_whisper = None


def load_whisper():
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        print("(Loading speech model...)")
        _whisper = WhisperModel("small", device="cpu", compute_type="int8", local_files_only=True)
    return _whisper


def record_until_enter():
    """Record from the mic until the user presses Enter again."""
    import numpy as np
    import sounddevice as sd

    chunks = []
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        callback=lambda data, *_: chunks.append(data.copy())):
        input("🎙️  Listening... press Enter when you're done.")
    return np.concatenate(chunks).flatten() if chunks else None


def transcribe(audio) -> str:
    import numpy as np

    if audio is None or len(audio) < SAMPLE_RATE * 0.4:
        print("(Recording too short — hold off on Enter until you've finished talking.)")
        return ""
    peak = float(np.abs(audio).max())
    print(f"(mic level: {peak * 100:.0f}%)")
    if peak < 0.002:
        print("(Mic is silent — check it isn't muted, and the right mic is the Windows default.)")
        return ""
    audio = (audio * (0.9 / peak)).astype(np.float32)  # boost quiet mics to full volume
    model = load_whisper()
    segments, _ = model.transcribe(audio, language="en", vad_filter=True,
                                   vad_parameters={"threshold": 0.3})
    text = " ".join(s.text.strip() for s in segments).strip()
    if not text:  # silence filter may have been too strict; try once without it
        segments, _ = model.transcribe(audio, language="en", vad_filter=False)
        # keep only confident speech, so background noise isn't "heard" as words
        kept = [s.text.strip() for s in segments
                if s.no_speech_prob < 0.5 and s.avg_logprob > -0.8]
        text = " ".join(kept).strip()
        if text.lower().strip(" .!?") in _HALLUCINATIONS:
            text = ""
    return text


# phrases Whisper commonly invents from pure noise
_HALLUCINATIONS = {"you", "thank you", "thanks for watching", "thank you for watching",
                   "bye", "okay", "so", "uh", "um", "hmm"}


_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]")


MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
KOKORO_VOICES = {"female": "af_heart", "male": "am_michael"}
_kokoro = None


def load_kokoro():
    """Natural offline voice. Returns None if the model files are missing."""
    global _kokoro
    if _kokoro is None:
        model = os.path.join(MODELS_DIR, "kokoro-v1.0.onnx")
        voices = os.path.join(MODELS_DIR, "voices-v1.0.bin")
        if not (os.path.exists(model) and os.path.exists(voices)):
            return None
        from kokoro_onnx import Kokoro
        _kokoro = Kokoro(model, voices)
    return _kokoro


def speak(text: str, age: int, voice: str = "female") -> None:
    clean = _EMOJI.sub("", text).replace("*", "").strip()
    if not clean:
        return
    kokoro = load_kokoro()
    if kokoro is not None:
        import sounddevice as sd
        speed = 0.9 if age >= 60 or age < 10 else 1.05
        samples, sr = kokoro.create(clean, voice=KOKORO_VOICES.get(voice, "af_heart"),
                                    speed=speed, lang="en-us")
        sd.play(samples, sr)
        sd.wait()
        return
    import pyttsx3  # fallback: Windows' built-in voice
    engine = pyttsx3.init()  # fresh engine each time avoids a Windows hang on repeat calls
    engine.setProperty("rate", 150 if age >= 60 or age < 10 else 180)
    engine.say(clean)
    engine.runAndWait()
    engine.stop()


# ---------- voice mood (Stage 4) ----------

def read_mood(audio, mem: dict, save: bool = True) -> str:
    """Estimate mood from HOW they sound. Returns a cautious hint for the model.
    Only numbers are stored (encrypted): never the audio itself."""
    try:
        import mood_graph as mg
    except Exception:
        return ""
    if mg.load_model() is None:
        return ""
    baseline = mg.Baseline(mem.get("voice_baseline"))
    result = mg.analyse(audio, baseline)
    if result is None:
        return ""
    mood, conf, d = result

    # Best tested setup: average with the Temporal GAT (it has its own per-window baseline)
    node_base, windows = mg.Baseline(mem.get("node_baseline")), None
    try:
        import numpy as np
        import tgat
        t = tgat.live_proba(audio, node_base)
        if t is not None:
            tprobs, tmode, windows = t
            probs = (np.array([d["probs"][m] for m in mg.MOODS]) + tprobs) / 2
            k = int(np.argmax(probs))
            mood, conf = mg.MOODS[k], float(probs[k])
            d["mode"] = "personal" if "personal" in (d["mode"], tmode) else "general"
            d["probs"] = dict(zip(mg.MOODS, probs.round(2)))
            result = (mood, conf, d)
    except Exception:
        pass  # Temporal GAT missing or failed: the graph-feature model alone still works

    print(f"(voice mood: {mood}, {conf:.0%}, {d['mode']} model)")
    if save:
        baseline.update(d["vector"])
        mem["voice_baseline"] = baseline.state()
        if windows is not None:
            for w in windows:
                node_base.update(w)
            mem["node_baseline"] = node_base.state()
        log = mem.setdefault("mood_log", [])
        log.append({"t": datetime.datetime.now().isoformat(timespec="minutes"),
                    "mood": mood, "conf": round(conf, 2)})
        mem["mood_log"] = log[-200:]
        save_memory(mem)
    return mg.describe_for_bot(result)


def show_mood_log(mem: dict) -> None:
    log = mem.get("mood_log", [])
    n = mem.get("voice_baseline", {}).get("n", 0)
    print(f"Voice baseline: {n} voice messages learned "
          f"({'personal model active' if n >= 15 else f'{max(0, 15 - n)} more until I know your normal voice'}).")
    if not log:
        print("No voice mood readings yet. Talk to me in --voice mode.")
        return
    from collections import Counter
    for e in log[-10:]:
        print(f"  {e['t'].replace('T', ' ')}  {e['mood']:15s} {e['conf']:.0%}")
    top = Counter(e["mood"] for e in log[-30:]).most_common()
    print("Recent overall: " + ", ".join(f"{m} ×{c}" for m, c in top))
    print("(These are rough guesses from your voice, not facts about how you feel.)")


def ask_profile() -> dict:
    print("Hey! I'm Buddy 👋  Before we start, two quick things so I can talk to you right.")
    name = input("What should I call you? ").strip().lstrip("﻿") or "friend"
    while True:
        try:
            age = int(input("And how old are you? ").strip())
            if 3 <= age <= 120:
                break
        except ValueError:
            pass
        print("Just a number is fine 🙂")
    return {"name": name, "age": age}


def main() -> None:
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5)
    except Exception:
        sys.exit("Ollama isn't running. Start the Ollama app, then run this again.")

    mem = load_memory()
    if "profile" not in mem:
        mem = {"profile": ask_profile(), "history": []}
        save_memory(mem)
        print(f"\nNice to meet you, {mem['profile']['name']}! 😊")
    else:
        print(f"Hey {mem['profile']['name']}, welcome back! 😊")

    voice = "--voice" in sys.argv
    if voice:
        load_whisper()
        if "voice" not in mem["profile"]:
            pick = input("Should I sound female or male? (f/m) ").strip().lower()
            mem["profile"]["voice"] = "male" if pick.startswith("m") else "female"
            save_memory(mem)
        try:  # warm up the mood analyser now so the first voice message isn't slow
            import numpy as np
            import mood_graph as mg
            if mg.load_model() is not None:
                t = np.linspace(0, 2, SAMPLE_RATE * 2, dtype=np.float32)
                mg.features(np.sin(2 * np.pi * 150 * t) * (1 + np.sin(3 * t)))
                import tgat
                tgat.load_live()
        except Exception:
            pass
        if load_kokoro() is None:
            print("(Natural voice files not found in models/, using Windows voice.)")
        print("🎤 Voice mode: press Enter (empty) to talk, or just type. /voice switches female/male.")
        print("💭 I also listen to HOW you sound to guess your mood. /mood shows what I've noticed.")
    print("(Commands: /private  /offline  /forget  /quit — your chats stay on this PC.)\n")
    private = False
    private_turns = []
    online = True
    print("🌐 Internet is ON for looking things up (only search words are sent). /offline turns it off.")

    while True:
        try:
            text = input("You: ").strip()
            mood_hint = ""
            if voice and not text:
                try:
                    audio = record_until_enter()
                    text = transcribe(audio)
                except (EOFError, KeyboardInterrupt):
                    raise
                except Exception as e:
                    print(f"(Couldn't use the microphone: {e}. You can type instead.)")
                    continue
                if not text:
                    print("(Didn't catch that, try again.)")
                    continue
                print(f"You (said): {text}")
                mood_hint = read_mood(audio, mem, save=not private)
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        cmd = text.lower()
        if cmd in ("/quit", "/exit", "bye"):
            print("Buddy: Take care! I'm here whenever you need me 💛")
            break
        if cmd == "/forget":
            if input("Erase everything I remember about you? (yes/no) ").strip().lower() == "yes":
                forget_everything()
                print("Done. I've forgotten everything. Restart me to begin fresh.")
                break
            continue
        if cmd == "/mood":
            show_mood_log(mem)
            continue
        if cmd == "/offline":
            online = not online
            print("📴 Internet OFF: nothing leaves this PC at all." if not online
                  else "🌐 Internet ON: I can look things up again.")
            continue
        if cmd == "/voice":
            mem["profile"]["voice"] = "male" if mem["profile"].get("voice") == "female" else "female"
            save_memory(mem)
            print(f"Switched to a {mem['profile']['voice']} voice.")
            continue
        if cmd == "/private":
            private = not private
            # Saving and web search resume after private mode, so the private part must leave the
            # context too, or it could be repeated in a saved reply or a search query.
            private_turns.clear()
            print("🔒 Private mode ON: nothing gets saved and no web searches." if private
                  else "Private mode OFF: I'll remember our chat again (I've forgotten the private part).")
            continue

        # Private turns live only in RAM (private_turns) and are never written to disk.
        target = private_turns if private else mem["history"]
        target.append({"role": "user", "content": text})
        print("Buddy: ", end="", flush=True)
        try:
            context = mem["history"] + private_turns
            distress = in_distress(text)
            if distress:  # this turn only; never stored in history
                context = context[:-1] + [{"role": "system", "content": SAFETY_HINT}] + context[-1:]
            if mood_hint:  # this turn only; never stored in history
                context = context[:-1] + [{"role": "system", "content": mood_hint}] + context[-1:]
            # no searching in private mode, so nothing private can end up in a query
            reply = chat([{"role": "system", "content": system_prompt(mem["profile"])}] + context,
                         allow_search=online and not private, never_send=(mem["profile"]["name"],))
        except Exception as e:
            print(f"(Couldn't reach the model: {e})")
            if distress:
                print("Buddy: " + safety_message(mem["profile"]["age"]))
            target.pop()
            continue
        if distress:
            note = safety_message(mem["profile"]["age"])
            print("💛 " + note)
            reply = reply.rstrip() + "\n\n" + note
        target.append({"role": "assistant", "content": reply})
        if voice:
            try:
                speak(reply, mem["profile"]["age"], mem["profile"].get("voice", "female"))
            except Exception as e:
                print(f"(Couldn't speak: {e})")
        if not private:
            save_memory(mem)


if __name__ == "__main__":
    main()
