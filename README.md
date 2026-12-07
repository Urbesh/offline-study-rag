# Study RAG — Offline Video Lecture Assistant

An AI-powered application that transforms recorded video lectures into an **interactive, searchable knowledge base**. Upload or download course videos, and the system will automatically transcribe, embed, and index them — letting you ask natural-language questions and get precise, context-aware answers complete with video timestamps. Everything runs **100 % locally** on your machine after the initial setup — no internet connection, no API keys, no cloud services required.

> **Status:** This project is under active development. The core pipeline and frontend are functional; additional features are planned for future releases.

---

## Table of Contents

- [How It Works](#-how-it-works)
- [Project Components](#-project-components)
  - [Backend](#backend)
  - [Frontend](#frontend)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Running the Application](#running-the-application)
- [Project Structure](#-project-structure)
- [License](#-license)

---

## How It Works

Study RAG uses a **Retrieval-Augmented Generation (RAG)** pipeline to turn video lectures into an interactive Q&A system:

1. **You provide videos** — either by pasting a YouTube URL or uploading local video files into a study session through the web interface.
2. **The system processes them** — it extracts audio, transcribes speech to text, splits the transcript into chunks, and stores vector embeddings in a local ChromaDB collection.
3. **You ask questions** — type any question about your lecture content, and the system retrieves the most relevant transcript chunks, generates and verifies a grounded answer with a local LLM, and displays the response along with exact video timestamp references so you can jump to the right spot in your lecture.

---

## Project Components

### Backend

The backend is a collection of Python modules, each responsible for one stage of the data pipeline and session storage:

#### 1. `Youtube_video_downloader.py` — Video Acquisition
Downloads videos from YouTube using `yt-dlp`. Accepts a URL and a target directory, supports a progress-hook callback for real-time download progress in the UI, skips playlists (`noplaylist`), and downloads HTTPS streams up to 720p merged into `.mkv`.

#### 2. `Video_to_MP3.py` — Audio Extraction
Extracts the audio track from video files (`.mp4`, `.webm`, `.mkv`) using `ffmpeg` via a subprocess call. It sanitises filenames to avoid filesystem issues and supports both batch conversion (an entire directory) and single-file conversion used by the frontend.

#### 3. `MP3_to_JSON.py` — Speech-to-Text Transcription
Transcribes audio files into structured JSON using **Faster-Whisper** (a CTranslate2-optimised port of OpenAI's Whisper). Key details:
- Standalone mode defaults to `large-v3`; the Streamlit UI lets you choose between `small` (faster) and `large-v3` (higher accuracy).
- Supports **NVIDIA GPU (CUDA)** and **CPU** execution.
- Uses the `translate` task, so non-English lectures are automatically translated to English during transcription.
- Output JSON includes the full transcript text, per-segment timestamps, detected language, and language probability.

#### 4. `Create_embeddings.py` — Vector Embedding & Indexing
Generates vector embeddings for each transcript chunk using Ollama's `bge-m3` embedding model and stores them in **ChromaDB** (a local, persistent vector database). Features include:
- **Robust batch processing** — sends chunks in batches of 50; if a batch fails, it falls back to one-by-one processing to isolate and skip problematic chunks, and manages Ollama `keep_alive` cleanly between indexing and generation.
- **Upsert & per-session collections** — uses `collection.upsert()` to avoid duplicate entries and isolates embeddings into session-specific ChromaDB collections.
- Each stored chunk includes metadata (source filename, start/end timestamps) for accurate citation.

#### 5. `Process_Incoming_updated.py` — Query & Answer Generation
Handles the RAG query pipeline end-to-end:
1. Embeds the user's question (and multi-view/follow-up terms) with `bge-m3`.
2. Queries the active session's ChromaDB collection (retrieving up to 12 chunks, plus focused/comparison lookup helpers when needed).
3. **Dynamically detects the course subject** from the retrieved video titles (using keyword frequency analysis) and incorporates recent conversation turns for follow-up questions.
4. Constructs a grounded prompt and generates + checks answers against the lecture excerpts using **Ollama's `qwen3:8b`** model (`validate_draft`, `check_depth`).
5. Supports both checked single-response (`answer_question`, used by the Streamlit UI) and streaming (`answer_question_stream`) modes.

#### 6. `study_sessions.py` — Session & Library Management
Manages multi-session workspaces via `Library` backed by SQLite (`Backend/sessions/library.sqlite3`):
- Creates, renames, lists, and deletes named study sessions, keeping a `Default Session` available at all times.
- Isolates each session's videos, extracted audio, transcripts, persistent chat history, and ChromaDB collection.
- Deletes individual videos (and their matching audio, transcript, and ChromaDB vectors) or entire sessions cleanly.

---

### Frontend

#### `app.py` — Streamlit Web Interface
A single-page **Streamlit** application that ties all backend modules together into an interactive study workspace:

- **Sidebar Panel:**
  - **Study Sessions** — create, switch, rename, and delete study sessions, or remove individual videos from the current session.
  - **Database Status** — shows the number of indexed chunks and processed videos at a glance, with a green "Database Ready" or yellow "No Data Yet" badge.
  - **YouTube Download** — paste a URL and download with a live progress bar.
  - **Local Upload** — drag-and-drop or browse for `.mp4` / `.webm` / `.mkv` files.
  - **Whisper & Processing Controls** — select the Whisper model (`small` or `large-v3`) and device (`Auto (prefer NVIDIA GPU)`, `NVIDIA GPU`, `CPU`), then run the Convert → Transcribe → Embed pipeline with per-step status updates and a stage-by-stage **processing performance dashboard**.
  - **Automatic Ollama Startup** — automatically starts a local Ollama instance (`127.0.0.1:11434`) if installed and not already running.

- **Main Chat Area:**
  - A conversational chat interface with suggestion chips for first-time users.
  - Evidence-checked AI responses with an expandable **Lecture references** section showing video names and timestamps.
  - Persistent chat history saved per session in SQLite.

- **Design:**
  - Custom CSS with Inter font, glassmorphism effects, gradient accents, and a dark-mode colour scheme.
  - The Whisper model is cached via `@st.cache_resource` across reruns for faster repeated processing.

---

## Architecture

The system follows a two-pipeline RAG architecture with per-session isolation:

```
┌─────────────────────────────────────────────────────────────────┐
│                      INGESTION PIPELINE                         │
│                                                                 │
│  YouTube URL ──┐                                                │
│                ├──► Video File ──► ffmpeg ──► Audio (.mp3)      │
│  Local Upload ─┘                                                │
│                                                                 │
│  Audio (.mp3) ──► Faster-Whisper ──► Transcript (.json)         │
│                                                                 │
│  Transcript ──► bge-m3 (Ollama) ──► Embeddings ──► ChromaDB     │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                       QUERY PIPELINE                            │
│                                                                 │
│  Question + History ──► bge-m3 ──► ChromaDB (session collection)│
│                                                                 │
│  Retrieved Chunks + Question ──► qwen3:8b (Ollama) ──► Checked  │
│                                    + Validation       Answer    │
│                                                     + References│
└─────────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Category | Technology | Purpose |
|---|---|---|
| **Language** | Python 3.13+ | Core application language |
| **Package Manager** | [uv](https://github.com/astral-sh/uv) | Fast Python package and project manager |
| **Frontend** | [Streamlit](https://streamlit.io/) | Interactive web UI |
| **Transcription** | [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) (`small` / `large-v3`) | Speech-to-text (GPU or CPU) |
| **Embeddings** | [Ollama](https://ollama.com/) + `bge-m3` | Text → vector embeddings |
| **LLM** | [Ollama](https://ollama.com/) + `qwen3:8b` | Grounded answer generation & verification |
| **Vector Database** | [ChromaDB](https://www.trychroma.com/) | Local persistent vector storage & retrieval |
| **Session Storage** | SQLite | Persistent study sessions & chat histories |
| **Video Download** | [yt-dlp](https://github.com/yt-dlp/yt-dlp) | YouTube video downloading |
| **Audio Extraction** | [ffmpeg](https://ffmpeg.org/) | Video → audio conversion |

---

## Getting Started

### Prerequisites

Make sure you have the following installed on your system before proceeding:

1. **Python 3.13+**
   - Download from [python.org](https://www.python.org/downloads/)
   - Verify: `python --version`

2. **uv** (Python package manager)
   - Install via the official script:
     ```bash
     # Windows (PowerShell)
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

     # macOS / Linux
     curl -LsSf https://astral.sh/uv/install.sh | sh
     ```
   - Verify: `uv --version`

3. **ffmpeg**
   - **Windows:** Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add the `bin` folder to your system `PATH`.
   - **macOS:** `brew install ffmpeg`
   - **Linux:** `sudo apt install ffmpeg`
   - Verify: `ffmpeg -version`

4. **Ollama**
   - Download and install from [ollama.com](https://ollama.com/download)
   - Verify: `ollama --version`

5. **NVIDIA GPU + CUDA** *(optional but highly recommended)*
   - A CUDA-capable GPU dramatically speeds up Whisper transcription. Without one, the system falls back to CPU (slower, but still functional).

---

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Urbesh/offline-study-rag.git
   cd offline-study-rag
   ```

2. **Install Python dependencies with uv:**
   ```bash
   uv sync
   ```
   This creates a virtual environment (`.venv`) and installs all dependencies from `pyproject.toml` and `uv.lock` automatically.

3. **Pull the required Ollama models:**
   ```bash
   ollama pull qwen3:8b
   ollama pull bge-m3
   ```
   > **Note:** Both models only need to be downloaded once; after that, inference and embeddings run completely offline.

---

### Running the Application

1. **Start the Ollama server** *(optional — the Streamlit app will also attempt to start local Ollama automatically if it is offline)*:
   ```bash
   ollama serve
   ```

2. **Launch the Streamlit app:**
   ```bash
   uv run streamlit run Frontend/app.py
   ```

3. **Open the app** in your browser at the URL shown in the terminal (usually `http://localhost:8501`).

4. **Start using it:**
   - Use the sidebar to download a YouTube video or upload a local video file.
   - Choose a Whisper model and transcription device, then click **"Process All Videos"**.
   - **small** is the Streamlit default for faster loading and decoding. Select **large-v3** for the previous accuracy settings. Both translate lectures to English.
   - **Auto (prefer NVIDIA GPU)** reports initialization errors and can fall back to CPU. Select **NVIDIA GPU** to surface the CUDA error and keep processing on the GPU. CUDA requires the NVIDIA runtime libraries matched to CTranslate2. See the [Faster-Whisper GPU requirements](https://github.com/SYSTRAN/faster-whisper#gpu).
   - The first use of each model may download its files. Run it once while online so the cached model is available for offline use.
   - Once processing is complete, ask questions in the chat!

---

## Project Structure

```
offline-study-rag/
├── Backend/
│   ├── Youtube_video_downloader.py   # Downloads YouTube videos via yt-dlp
│   ├── Video_to_MP3.py               # Extracts audio using ffmpeg
│   ├── MP3_to_JSON.py                # Transcribes audio with Faster-Whisper
│   ├── Create_embeddings.py          # Generates embeddings & indexes in ChromaDB
│   ├── Process_Incoming_updated.py   # RAG query pipeline (retrieval + LLM)
│   ├── study_sessions.py             # SQLite-backed study session & library manager
│   ├── chroma_db/                    # Local ChromaDB vector store (gitignored)
│   └── sessions/                     # Session database & per-session media/transcripts (gitignored)
├── Frontend/
│   └── app.py                        # Streamlit web application
├── pyproject.toml                    # Project metadata & dependencies
├── uv.lock                           # Locked dependency versions
├── .python-version                   # Python version pin (3.13)
├── .gitignore                        # Git ignore rules
├── CHANGELOG.md                      # Project changelog
├── LICENSE                           # MIT License
└── README.md                         # This file
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

© 2026 Urbesh Mondal
