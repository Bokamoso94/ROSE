# 🌹 ROSE — Your Personal Assistant

> A warm, conversational, capable personal assistant with natural voice, memory, and personality.

---

## ✨ Features (Phase 1)

- **Natural Voice Conversation** — Feminine, warm voice via Edge TTS (`en-US-AriaNeural`)
- **Speech Recognition** — Local, fast STT via faster-whisper (no cloud)
- **Personality System** — 5 modes: Friend, Personal Assistant, Professional Secretary, Researcher, Technical Expert
- **Memory** — Remembers you (name, preferences, facts) with full user control
- **NVIDIA NIM** — Powered by Nemotron 3 Ultra via NVIDIA NIM
- **Honest AI** — Never pretends to be human, transparent about capabilities

---

## 🚀 Quick Start

### 1. Prerequisites

- **Python 3.13** (already in your `.venv`)
- **NVIDIA NIM API Key** — Get one free at [build.nvidia.com](https://build.nvidia.com/)
- **Windows 10/11** (tested on your machine)

### 2. Install Dependencies

```bash
# Activate venv
.\.venv\Scripts\activate

# Install packages
pip install -r requirements.txt
```

### 3. Configure API Key

```bash
# Copy example and edit
copy .env.example .env
# Edit .env and add your NIM_API_KEY
```

Or set it directly in PowerShell:
```powershell
$env:NIM_API_KEY = "your_key_here"
```

### 4. Run ROSE

```bash
# Text mode (voice input comes in next update)
.\.venv\Scripts\python -m src.main
```

### 5. Talk to ROSE

```
> You: Hi Rose, I'm Bokamoso.
[Rose] Hi Bokamoso! Lovely to meet you. I'm Rose — your personal assistant...
```

---

## 💬 Memory Commands

Control what ROSE remembers — **you're in charge**:

| Command | Example |
|---------|---------|
| `rose remember <category> <key> <value>` | `rose remember user_facts birthday March 15` |
| `rose forget <category> <key>` | `rose forget user_facts birthday` |
| `rose forget <category>` | `rose forget user_preferences` |
| `rose memory show` | Shows all memory |
| `rose memory clear <category>` | Clears a category |
| `rose memory clear` | **Nuclear option** — clears everything |

**Categories:** `user_facts`, `user_preferences`, `conversation_context`, `tasks_and_reminders`, `corrections`

---

## 🎭 Personality Modes

ROSE switches modes naturally based on what you're doing:

| Mode | Vibe | Triggers |
|------|------|----------|
| **Friend** | Warm, casual, humorous | Default, "chat", "how are you" |
| **Personal Assistant** | Organised, proactive | "remind me", "schedule", "plan" |
| **Professional Secretary** | Polished, formal | "draft email", "meeting notes" |
| **Researcher** | Curious, thorough, cites sources | "research", "look up", "compare" |
| **Technical Expert** | Precise, code-aware | "code", "debug", "build", "refactor" |

**Force a mode:** "Rose, as my researcher, look up..."

---

## ⚙️ Customisation

### Personality (`config/personality.yaml`)
- Greetings by time of day
- Nickname rotation (Bokamoso, Bk, friend, Bokamoso Boss)
- Mode behaviours and example phrases
- Voice settings per mode
- Honesty rules, humour style, proactivity limits

### Settings (`config/settings.yaml`)
- NIM endpoint, model, parameters
- TTS voice, rate, pitch, volume
- STT model size, device, language
- Memory file path

### Voices (Edge TTS)
Run to list all feminine voices:
```bash
.\.venv\Scripts\python -c "import edge_tts; import asyncio; print(asyncio.run(edge_tts.list_voices()))"
```

Popular choices for ROSE:
- `en-US-AriaNeural` (default — warm, conversational)
- `en-GB-SoniaNeural` (warm UK)
- `en-US-JennyNeural` (friendly US)
- `en-AU-NatashaNeural` (warm Australian)

---

## 📁 Project Structure

```
C:\JARVIS\
├── config/
│   ├── personality.yaml    # ROSE's soul — personality, greetings, modes
│   └── settings.yaml       # Technical settings (NIM, voice, memory paths)
├── memory/
│   └── memory.json         # Your facts & preferences (auto-created)
├── src/
│   ├── main.py             # Entry point
│   ├── rose/
│   │   ├── personality.py  # Personality engine
│   │   ├── memory.py       # Memory store with user commands
│   │   ├── llm/
│   │   │   └── nim_client.py    # NVIDIA NIM HTTP client
│   │   └── voice/
│   │       ├── tts.py      # Edge TTS wrapper
│   │       └── stt.py      # faster-whisper wrapper
│   └── utils/
│       └── config.py       # Settings loader (YAML + env vars)
├── .env                    # Your API keys (gitignored)
├── .env.example            # Template
├── requirements.txt
└── README.md
```

---

## 🗺️ Roadmap

| Phase | Focus | Timeline |
|-------|-------|----------|
| **1** | Voice, Personality, Memory, NIM | ✅ **Now** |
| **2** | Natural conversation flow, interruptions, emotional tone | Next |
| **3** | Windows actions (apps, volume, files) | |
| **4** | File/folder management (natural language) | |
| **5** | Web browsing & research | |
| **6** | PowerPoint create/edit/present | |
| **7** | Modular agent architecture | |

---

## 🛠️ Development

### Run with config reload
```bash
.\.venv\Scripts\python -m src.main --reload
```

### Test TTS voices
```bash
.\.venv\Scripts\python -c "
import asyncio, edge_tts
async def test():
    voices = await edge_tts.list_voices()
    for v in voices:
        if v['Gender'] == 'Female':
            print(f\"{v['ShortName']}: {v['Locale']}\")
asyncio.run(test())
"
```

### Test STT
```bash
.\.venv\Scripts\python -c "
from src.rose.voice import get_stt
stt = get_stt()
print('Say something...')
text = stt.listen_and_transcribe()
print(f'You said: {text}')
"
```

---

## 📝 Notes

- **First run** downloads Whisper model (~150MB for `base`) — cached after
- **NIM API** requires internet; local NIM possible for offline
- **Memory** is plain JSON — you can read/edit `memory/memory.json` directly
- **Personality** is all in `config/personality.yaml` — no code changes to tweak

---

## 💖 For Bokamoso

Built with care. ROSE remembers you prefer variety in address, natural greetings, and honesty about being AI. She's here to help — not to pretend.

> "I'm Rose. I don't have feelings, but I care about being genuinely helpful. How can I help today?"