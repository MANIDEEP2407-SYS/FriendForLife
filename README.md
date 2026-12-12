# FriendForLife

A private AI friend you can talk to about anything. It runs on your own computer, adapts how it talks to your age, speaks with a natural voice, can look things up online, and notices your mood from *how* you sound.

## Features

- **Adapts to you**: asks your name and age, then talks like a friend your age (simple for kids, Gen Z for teens and young adults, calm and clear for older people).
- **Private by design**
  - The AI model runs locally via [Ollama](https://ollama.com). Your conversations never leave your PC.
  - Memory is encrypted with Windows DPAPI: only your Windows account on your PC can read it.
  - `/private` chats without saving anything, and `/forget` securely erases all memory.
- **Voice**: push-to-talk speech recognition (faster-whisper) and a natural voice (Kokoro), both fully offline.
- **Internet**: looks things up with DuckDuckGo when you ask about facts or news. Only the short search query is sent, and it's shown on screen. `/offline` turns it off.
- **Voice mood detection (research)**: builds a graph of how 15 voice features (pitch, loudness, jitter, shimmer, MFCCs…) relate over time, learns your normal voice, and gives the AI a gentle hint about how you might be feeling.

## Setup (Windows)

1. Install [Ollama](https://ollama.com) and pull a model:
   ```
   ollama pull qwen2.5:14b
   ```
2. Install the Python packages (Python 3.12):
   ```
   pip install -r requirements.txt
   ```
3. Voice model: download `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the [kokoro-onnx releases](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) into a `models/` folder.
4. Speech recognition: the faster-whisper `small` model downloads on first use (the bot loads it offline after that). To fetch it once:
   ```
   python -c "from faster_whisper import WhisperModel; WhisperModel('small')"
   ```
5. Mood models (optional):
   - Download the [RAVDESS speech set](https://zenodo.org/records/1188976) (`Audio_Speech_Actors_01-24.zip`) and unzip it into `data/ravdess/`.
   - Download [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) audio into `data/cremad/AudioWAV/` (it needs Git LFS):
     ```
     git clone --filter=blob:none --no-checkout https://github.com/CheyneyComputerScience/CREMA-D.git data/cremad
     git -C data/cremad sparse-checkout set AudioWAV
     git -C data/cremad checkout master
     ```
   - Train both models (the second needs an NVIDIA GPU to finish in reasonable time):
     ```
     python train_mood.py
     python tgat.py
     ```

## Run

```
python friend_bot.py            # text chat
python friend_bot.py --voice    # voice chat
```

In voice mode, press **Enter** once to start talking and **Enter** again when you're done (don't hold it).

| Command | What it does |
|---|---|
| `/voice` | Switch between female and male voice |
| `/mood` | Show the moods it has noticed in your voice |
| `/private` | Toggle private mode (nothing saved, no web search) |
| `/offline` | Toggle internet access |
| `/forget` | Erase everything it remembers |
| `/quit` | Exit |

## Files

| File | Purpose |
|---|---|
| `friend_bot.py` | The chatbot: personality, memory, voice, web search |
| `mood_graph.py` | Voice feature extraction, feature-relationship graphs, personal baseline |
| `train_mood.py` | Trains and evaluates the graph-feature mood model on RAVDESS + CREMA-D (speaker-independent and cross-dataset) |
| `tgat.py` | Temporal Graph Attention Network: a graph per 0.5 s window, GAT layers + GRU over time |
| `results.md`, `results_tgat.md` | Evaluation results |

## Results (4 moods, 8,882 clips, 115 speakers, speakers never seen in training)

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Plain voice stats, general | 0.565 | 0.581 |
| Plain + graph features, personal baseline | 0.676 | 0.708 |
| Temporal GAT alone, personal | 0.635 | 0.652 |
| **Temporal GAT + graph-feature model, personal** (used by the bot) | **0.686** | **0.711** |

Cross-dataset (train on one corpus, test on the other) drops to about 0.35–0.39, so expect lower accuracy on everyday speech. Chance is 0.25.

## Notes

- Mood detection is a rough guess, trained on acted speech. It's used only as a hint and never stated as fact.
- This is not a replacement for professional help. If you're struggling, please reach out to someone you trust or a local helpline.
- RAVDESS is licensed CC BY-NC-SA 4.0 (non-commercial use only), so models trained on it carry the same restriction. CREMA-D is under the Open Database License (ODbL).
