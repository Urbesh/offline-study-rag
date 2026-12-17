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
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Hardware compatibility](#hardware-compatibility)
  - [Running the Application](#running-the-application)
- [Project Structure](#-project-structure)
- [Changelog](#changelog)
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
4. Constructs a grounded prompt and generates + checks answers against the lecture excerpts using a local Ollama chat model selected by the Streamlit runtime.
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
│  Retrieved Chunks + Question ──► Local LLM (Ollama) ──► Checked  │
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
| **LLM** | [Ollama](https://ollama.com/) + an automatically selected local chat model | Grounded answer generation & verification |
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

3. **Install BGE-M3 for lecture indexing and search.** Every configuration uses this embedding model.

   ```powershell
   ollama pull bge-m3
   ```

4. **Install one chat model** using the command for your GPU below. For example, an RTX 3050 with 4 GB of VRAM can start with `ollama pull qwen3:4b`.

### Hardware compatibility

Use `nvidia-smi` to check your NVIDIA GPU's total and available VRAM. The table assumes a 4,096-token context and one GPU workload at a time. Choose the Whisper setting in the app when processing a video.

| GPU VRAM | Recommended chat model | Approx. download | Whisper setting | PowerShell command |
| --- | --- | ---: | --- | --- |
| 2 GB | Qwen3 0.6B | 523 MB | Small on CPU | `ollama pull qwen3:0.6b` |
| 4 GB | Qwen3 4B | 2.5 GB | Small | `ollama pull qwen3:4b` |
| 6 GB | Qwen3 4B | 2.5 GB | Small | `ollama pull qwen3:4b` |
| 8 GB | Qwen3 8B | 5.2 GB | Small | `ollama pull qwen3:8b` |
| 12 GB | Qwen3 14B | 9.3 GB | Large-v3 | `ollama pull qwen3:14b` |
| 16 GB | Qwen3 14B | 9.3 GB | Large-v3 | `ollama pull qwen3:14b` |
| 24 GB | Qwen3 32B | 20 GB | Large-v3 | `ollama pull qwen3:32b` |

If memory is tight, try `ollama pull qwen3:1.7b` (1.4 GB). Smaller models may struggle with detailed comparisons and structured answers. For CPU-only systems, start with Qwen3 1.7B and select **CPU** for transcription.

**How automatic selection works.** The Streamlit app checks installed local Ollama models and estimates which will fit in available NVIDIA VRAM. It can try another compatible model if loading or structured output fails. The sidebar shows the selected model. Switching chat models leaves your BGE-M3 lecture index intact.

The [Ollama Qwen3 library](https://ollama.com/library/qwen3) lists download sizes. Allow extra memory for context and runtime buffers. Only Qwen3 8B on an 8 GB RTX 5060 has been tested end to end here. Other rows are starting points. Run `ollama list` to verify installation and `ollama ps` during an answer to check GPU or CPU use.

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
├── .github/
│   ├── scripts/
│   │   └── sync_changelog.py         # Syncs CHANGELOG.md into README.md
│   └── workflows/
│       └── sync-changelog.yml        # GitHub Action to keep README.md synced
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

## Changelog

<!-- CHANGELOG:START -->

### [Unreleased]

#### Added

- Automatically selects an installed local Ollama chat model based on available NVIDIA VRAM and estimated memory needs. The sidebar shows the selected model and, while it is loaded, whether it runs on the GPU, CPU, or both.
- The [README hardware guide](README.md#hardware-compatibility) lists recommended Qwen3 models for 2–24 GB GPUs, download sizes, PowerShell installation commands, Whisper settings, and a CPU-only option.
- Video processing now runs in the background. You can switch study sessions and submit questions while a lecture is being transcribed. If the GPU is busy, the chat shows which task is running and how long your question has waited.
- The sidebar shows GPU utilization, VRAM usage, and query cache hits so you can see when the GPU is working and when a search reuses an embedding.

#### Changed

- The Streamlit app can try another installed model if loading fails or the response does not match the required JSON schema. Changing chat models keeps the existing BGE-M3 index, so you can switch without reprocessing lectures.
- The app keeps up to 64 recent query embeddings in memory. Repeating the same search can skip loading BGE-M3. Each search still checks the current study session, so newly indexed lectures can appear in the answer.
- Transcription, indexing, and chat take turns using the GPU to reduce memory pressure on cards with limited VRAM. Before GPU transcription, the app asks Ollama to unload the last chat model used by the app. It releases Whisper before indexing begins.
- Phase 2 uses the existing retrieval, answer generation, and validation logic. Existing sessions and indexed lectures work without reprocessing.

<details>
<summary>Older releases (0.2.1, 0.2.0, 0.1.1, 0.1.0)</summary>

### [0.2.1] - 2026-12-14

#### Added

- Developer diagnostics panel (`Developer tools · Answer diagnostics` and `show_trace`) in `Frontend/app.py`, enabled on `127.0.0.1` when launched with `--developer`, displaying retrieval/generation/total timings, model call counts, retries, fallbacks, and validation issues.
- Per-request execution tracing (`ContextVar("study_trace")`, `record_issue`, and `diagnostics` parameter on `answer_question`) in `Backend/Process_Incoming_updated.py`.
- Audience-adaptive response shaping (`BEGINNER`, `ADVANCED`, `DETAIL_QUERY`, and `response_shape`) in `Backend/Process_Incoming_updated.py` to tailor depth and style for beginner/ELI5, academic, and exact-detail questions.
- Span-constrained evidence selection (`evidence_options`), structured fallback formatting (`fallback`), and scope-narrowing safeguards (`narrow_payment_claim`) in `Backend/Process_Incoming_updated.py`.

#### Changed

- Updated `TUTOR_STYLE` and prompt instructions in `Backend/Process_Incoming_updated.py` to adapt vocabulary to the target audience, distinguish teaching analogies from lecture events, and keep named categories separate from application examples.
- Updated `search_text` and `prepare_answer` in `Backend/Process_Incoming_updated.py` to strip trailing audience phrases from search terms and prioritize subject-matching passages for `DETAIL_QUERY` questions.
- Replaced `check_depth` with `check_coverage` and `style_issue` in `Backend/Process_Incoming_updated.py` to separate factual coverage from retry-only style checks, detect duplicate sentences and truncated responses (`done_reason == "length"`), and preserve verified concise drafts when exact metrics are missing.
- Updated `checked_answers` and `bullet_summary` in `Backend/Process_Incoming_updated.py` to disable thinking mode (`think=False`), handle transient retry errors when a verified draft is available, and track retry/fallback telemetry.

#### Benchmarks

| Metric                       | Previous |      Latest |
| ---------------------------- | -------: | ----------: |
| Manual quality score         |    78.3% |   **87.0%** |
| Questions requiring fallback |        9 |       **1** |
| Validation retries           |       10 |       **3** |
| Model calls                  |       32 |      **25** |
| Average response time        |    9.23s |   **6.66s** |
| Total benchmark time         |  212.27s | **153.27s** |

#### Dev Notes

- Reduced unnecessary answer rejection.
- Prevented rule numbers from being mistaken for invented facts.
- Improved handling of unsupported spending-limit assumptions.
- Changed retries to avoid repeating rejected answers.
- Improved responses to questions requesting missing information.
- I think this is the best I can do with the current state of my knowledge. I know answer quality can be improved with model changes and other tweaks, but I'm not sure how to implement them without making things worse. At least for now, I will stop improving the answer generation part and move on to CPU and GPU optimization. Since recent Python versions offer free-threaded builds without the GIL, I will try to parallelize the pipeline with multithreading after acquiring sufficient knowledge about it. Recent builds were completed quickly thanks to Codex and Claude, but relying solely on AI agents without having the proper knowledge is like running through a field of landmines—so I will use AI agents as a tool, not as a crutch.

---

### [0.2.0] - 2026-12-08

#### Added

- Multi-session management in `Backend/study_sessions.py` (`Library`) backed by SQLite (`Backend/sessions/library.sqlite3`), supporting named sessions, chat history persistence, and per-session media/ChromaDB collection isolation.
- Whisper model and device selection (`load_whisper_model`), Ollama availability check (`ensure_ollama`), video duration tracking, and performance dashboard helpers in `Frontend/app.py`.
- Conversation history support, focused/comparison retrieval helpers, answer validation, and streaming responses (`answer_question_stream`) in `Backend/Process_Incoming_updated.py`.
- Initial `CHANGELOG.md`.

#### Changed

- Updated `Backend/Create_embeddings.py` to support per-session ChromaDB collection names (`collection_name`) and manage Ollama embedding `keep_alive` lifetimes.
- Updated `Backend/Youtube_video_downloader.py` to select HTTPS streams up to 720p merged into `.mkv` and disable playlist downloads (`noplaylist`).
- Updated `.gitignore` to exclude `chroma_db/` and `sessions/`.
- Updated `README.md` with Whisper model/device notes and current project structure.

#### Project Status

| Component                | Status                     |
| ------------------------ | -------------------------- |
| Information retrieval    | 🟢 Excellent for questions |
| Conversational memory    | 🟢 Working                 |
| Context retention        | 🟢 Working                 |
| Factual accuracy         | 🟡 Needs improvement       |
| Instruction following    | 🟡 Inconsistent            |
| Hallucination prevention | 🟢 Improved                |
| Response presentation    | 🟢 Improved                |

#### Performance Comparison

| Test                     |  Previous |   Current |
| ------------------------ | --------: | --------: |
| Basic factual accuracy   |       6/6 |       6/6 |
| Conversational memory    |      8/14 |     10/14 |
| Hallucination prevention |      5/10 |      9/10 |
| Analytical reasoning     |       3/8 |       6/8 |
| Instruction following    |       5/8 |       5/8 |
| **Total**                | **27/46** | **36/46** |
| **Percentage**           | **58.7%** | **78.3%** |

#### Dev Notes

- Focused on resolving the major limitations present in earlier versions of the project.
- Added support for creating, renaming, and deleting multiple study sessions.
- Added support for deleting individual videos from the active session.
- Added a performance dashboard to monitor RAG processing latency.
- Improved response latency; while not yet optimal, overall responsiveness is noticeably better.

---

### [0.1.1] - 2026-07-11

#### Added

- Streamlit web frontend (`Frontend/app.py`) and `streamlit>=1.45.0` dependency in `pyproject.toml`.
- Expanded `README.md` with setup, usage instructions, and project structure documentation.

#### Changed

- Updated backend pipeline scripts (`Backend/Video_to_MP3.py`, `Backend/Create_embeddings.py`, `Backend/Process_Incoming_updated.py`, `Backend/Youtube_video_downloader.py`) to integrate with the Streamlit frontend.

#### Removed

- Removed legacy `Backend/prompt.txt` and `Backend/response.txt` files.
- Removed accidentally committed sample audio and `Backend/chroma_db/` artifacts from repository history.

---

### [0.1.0] - 2026-05-17

#### Added

- Initial backend RAG pipeline:
  - `Backend/Youtube_video_downloader.py` (YouTube download via `yt-dlp`)
  - `Backend/Video_to_MP3.py` (audio extraction via `ffmpeg`)
  - `Backend/MP3_to_JSON.py` (transcription via `faster-whisper`)
  - `Backend/Create_embeddings.py` (embedding generation via Ollama `bge-m3` and indexing in ChromaDB)
  - `Backend/Process_Incoming_updated.py` (RAG retrieval and LLM inference via Ollama)
- Project configuration (`pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`, `LICENSE`, `README.md`).

</details>

See [CHANGELOG.md](CHANGELOG.md) for the standalone changelog file.

<!-- CHANGELOG:END -->

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

© 2026 Urbesh Mondal
