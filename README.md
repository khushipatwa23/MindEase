# 🧠 MindEase

**A gentle, privacy-friendly mental-health support chatbot.** MindEase listens to how you feel, recognises the emotion behind a message, and responds with empathy, a small self-care activity and a kind reminder. It also has a guided breathing exercise and a page of crisis helplines.

It runs on any laptop (macOS, Windows or Linux) with **no GPU**. An optional fine-tuned **Falcon-7B + LoRA** model can be switched on when an NVIDIA GPU is available.

![MindEase chat](docs/screenshots/02-chat-anxiety.png)

> ⚠️ MindEase is a student project for supportive conversation. It is **not** a replacement for a qualified mental-health professional, diagnosis, treatment or emergency services. If you are in crisis in India, call **Tele-MANAS 14416** (24×7, free) or **112** for emergencies.

---

## ✨ Features

| | |
|---|---|
| 💬 **Empathetic chat** | 240+ curated intents (low mood, anxiety, loneliness, grief, joy and more) with 1,100+ example phrases |
| 🎯 **Semantic understanding** | MiniLM sentence embeddings match *meaning*, not just keywords. A TF-IDF fallback works fully offline |
| 🌱 **Self-care suggestions** | Every reply includes a small, concrete activity and a reflective reminder |
| 🪞 **"What I'm hearing" panel** | Reflects the detected theme (anxiety, sadness, joy…) back to the user |
| 🆘 **Safety first** | Crisis language is detected *before* anything else and always answered with helpline numbers |
| 🌬️ **Breathe tab** | Animated box-breathing guide (4-4-4-4) |
| 📞 **Get help tab** | Tele-MANAS and emergency numbers in one place |
| 🤖 **Optional LLM** | Fine-tuned Falcon-7B-Instruct LoRA adapter for messages the dataset doesn't cover (GPU only) |

## 📸 Screenshots

| Welcome | Anxiety & sleep |
|---|---|
| ![Home](docs/screenshots/01-home.png) | ![Anxiety](docs/screenshots/02-chat-anxiety.png) |
| **Sharing good news** | **Crisis support** |
| ![Joy](docs/screenshots/03-chat-joy.png) | ![Crisis](docs/screenshots/04-crisis-support.png) |
| **Box breathing** | **Get help** |
| ![Breathe](docs/screenshots/05-breathe.png) | ![Help](docs/screenshots/06-get-help.png) |

---

## 🚀 Quick start

Requires **Python 3.10 or newer**.

```bash
git clone https://github.com/khushipatwa23/MindEase.git
cd MindEase

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at **http://localhost:8501**.

The first launch downloads the small MiniLM model (~90 MB) and caches the pattern embeddings in `.cache/`. Later launches start in a couple of seconds. With no internet connection, MindEase falls back to TF-IDF matching automatically.

### Command-line options

Streamlit's own options go before `--`, MindEase's options go after it:

```bash
streamlit run app.py --server.port 8000          # different port
streamlit run app.py -- --embedder tfidf         # force the offline matcher (no model download)
streamlit run app.py -- --debug                  # log match scores for every message
streamlit run app.py -- --llm falcon             # enable the Falcon-7B fallback (see below)
```

### Deploy for free

Push the repo to GitHub, then create an app on [Streamlit Community Cloud](https://share.streamlit.io) pointing at `app.py`. It installs `requirements.txt` automatically.

### Optional: Falcon-7B + LoRA (NVIDIA GPU)

The repo includes a LoRA adapter (`models/falcon7b-lora-adapter-v3`, 9 MB), fine-tuned on `data/training_pairs.json`, for [tiiuae/falcon-7b-instruct](https://huggingface.co/tiiuae/falcon-7b-instruct). It is used only for messages that don't match the dataset.

```bash
pip install -r requirements-llm.txt
streamlit run app.py -- --llm falcon
```

* Needs an NVIDIA (CUDA) GPU with ~8 GB VRAM (it runs in 4-bit with bitsandbytes). Apple Silicon Macs can't run it.
* The base model (~14 GB) downloads on the first message that needs it, so the UI still opens instantly.
* Without a GPU the flag is ignored with a warning, and the app keeps working in retrieval mode.

---

## 🧩 How it works

```mermaid
flowchart LR
    A[User message] --> B{Crisis language?}
    B -- yes --> H[Helpline response<br/>Tele-MANAS 14416 / 112]
    B -- no --> C{Small talk?}
    C -- yes --> S[Greeting / thanks / goodbye]
    C -- no --> D[MiniLM or TF-IDF<br/>similarity search]
    D --> E{Score ≥ threshold?}
    E -- yes --> R[Curated response<br/>+ activity + reminder]
    E -- no --> F{Falcon enabled?}
    F -- yes --> G[Falcon-7B + LoRA<br/>generated reply]
    F -- no --> Q[Gentle follow-up question]
```

## 🔄 What changed from v1

v1 was a single `app.py` that only ran on an NVIDIA GPU. v2 keeps the same core flow (small talk → dataset match → Falcon for anything else) and the same reply format (response + suggested activity + reminder), with these changes:

| | v1 | v2 |
|---|---|---|
| **Falcon fallback** | Always on, loaded at startup, so a GPU was required | **Off by default** so the app runs on any laptop. Turn it on with `--llm falcon`. It loads on the first message that needs it |
| **When Falcon is off or unavailable** | App could not start | Replies with a gentle follow-up question |
| **Crisis check** | None | Runs first. Self-harm or suicide messages (including the `sad_selfharm` intent) always get helpline numbers |
| **Small talk** | Exact text only (`hi` works, `Hi!` doesn't) | Ignores punctuation and accepts more phrasings |
| **Match threshold (MiniLM)** | 0.65 | 0.50. At 0.65, correct matches such as breakup, family conflict and exam fear were rejected. Off-topic messages still score below 0.50 |
| **If MiniLM can't load** | App crashed | Falls back to an offline TF-IDF matcher |
| **Dataset** | Used as-is | Entries with the same tag are merged and duplicate phrases removed |
| **Falcon generation** | 100 tokens | 120 tokens, a repetition penalty, "2–4 sentences" in the prompt, and replies are cut off if the model starts writing the user's next turn |
| **Interface** | Gradio, chat only | Streamlit, with a theme panel, Breathe tab and Get help tab |
| **Repository** | Everything in a 230 MB zip in Git LFS | Plain source files (~12 MB). Training checkpoints, tokenized caches and chat logs removed |

To get v1's behaviour back on a GPU machine:

```bash
pip install -r requirements-llm.txt
MINDEASE_MINILM_THRESHOLD=0.65 streamlit run app.py -- --llm falcon
```

## 📁 Project structure

```
MindEase/
├── app.py                       # Streamlit app (entry point)
├── mindease/
│   ├── config.py                # settings (all overridable via env vars)
│   ├── knowledge.py             # dataset loading + MiniLM / TF-IDF matchers
│   ├── responder.py             # reply pipeline
│   ├── safety.py                # crisis detection + helpline message
│   ├── llm.py                   # optional lazy-loaded Falcon + LoRA
│   └── ui_content.py            # UI text, labels and styles
├── data/
│   ├── emotions_dataset.json    # intents: patterns, responses, activities, follow-ups
│   └── training_pairs.json      # input/output pairs used to fine-tune the adapter
├── models/
│   └── falcon7b-lora-adapter-v3/
├── tests/                       # pytest suite
├── docs/screenshots/
├── .streamlit/config.toml       # theme and settings
├── requirements.txt             # core (CPU)
└── requirements-llm.txt         # optional GPU extras
```

## ⚙️ Configuration

Every setting can also be set with an environment variable:

| Variable | Default | Description |
|---|---|---|
| `MINDEASE_EMBEDDER` | `auto` | `auto`, `minilm` or `tfidf` |
| `MINDEASE_MINILM_THRESHOLD` | `0.50` | minimum similarity for a dataset reply (MiniLM) |
| `MINDEASE_TFIDF_THRESHOLD` | `0.30` | minimum similarity for a dataset reply (TF-IDF) |
| `MINDEASE_LLM` | `off` | `off` or `falcon` |
| `MINDEASE_BASE_MODEL` | `tiiuae/falcon-7b-instruct` | base model for the adapter |
| `MINDEASE_DATASET` | `data/emotions_dataset.json` | path to the intents file |

## ➕ Extending the dataset

Add an entry to `data/emotions_dataset.json`:

```json
{
  "tag": "anxiety_exams",
  "patterns": ["I'm scared about my exams", "exam stress is killing me"],
  "responses": ["Exams can feel huge. It makes sense you're stressed."],
  "activities": ["Try a 25-minute study block followed by a 5-minute walk"],
  "follow_up_questions": ["Which subject feels the most overwhelming right now?"]
}
```

Entries that share a tag are merged automatically, and the embedding cache rebuilds itself when the data changes.

## 🧪 Tests

```bash
pip install pytest
pytest -q
```

The tests cover dataset loading, crisis detection (including common idioms such as "this exam is killing me", which must *not* trigger it), small talk, intent matching, and MiniLM paraphrase understanding (those tests are skipped automatically when the model is not available offline).

## 🔒 Privacy

* Conversations are kept only in the browser session. Nothing is written to disk.
* Streamlit usage statistics are disabled in `.streamlit/config.toml`.

## 🙏 Acknowledgements

* [Streamlit](https://streamlit.io) · [sentence-transformers](https://www.sbert.net) · [Hugging Face PEFT](https://github.com/huggingface/peft)
* [Falcon-7B-Instruct](https://huggingface.co/tiiuae/falcon-7b-instruct) by TII
* Helpline information: [Tele-MANAS, Ministry of Health & Family Welfare, Govt. of India](https://dghs.mohfw.gov.in/national-mental-health-programme.php)
