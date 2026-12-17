# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Automatically selects an installed local Ollama chat model based on available NVIDIA VRAM and estimated memory needs. The sidebar shows the selected model and, while it is loaded, whether it runs on the GPU, CPU, or both.
- The [README hardware guide](README.md#hardware-compatibility) lists recommended Qwen3 models for 2–24 GB GPUs, download sizes, PowerShell installation commands, Whisper settings, and a CPU-only option.
- Video processing now runs in the background. You can switch study sessions and submit questions while a lecture is being transcribed. If the GPU is busy, the chat shows which task is running and how long your question has waited.
- The sidebar shows GPU utilization, VRAM usage, and query cache hits so you can see when the GPU is working and when a search reuses an embedding.

### Changed

- The Streamlit app can try another installed model if loading fails or the response does not match the required JSON schema. Changing chat models keeps the existing BGE-M3 index, so you can switch without reprocessing lectures.
- The app keeps up to 64 recent query embeddings in memory. Repeating the same search can skip loading BGE-M3. Each search still checks the current study session, so newly indexed lectures can appear in the answer.
- Transcription, indexing, and chat take turns using the GPU to reduce memory pressure on cards with limited VRAM. Before GPU transcription, the app asks Ollama to unload the last chat model used by the app. It releases Whisper before indexing begins.
- Phase 2 uses the existing retrieval, answer generation, and validation logic. Existing sessions and indexed lectures work without reprocessing.

---

## [0.2.1] - 2026-12-14

### Added

- Developer diagnostics panel (`Developer tools · Answer diagnostics` and `show_trace`) in `Frontend/app.py`, enabled on `127.0.0.1` when launched with `--developer`, displaying retrieval/generation/total timings, model call counts, retries, fallbacks, and validation issues.
- Per-request execution tracing (`ContextVar("study_trace")`, `record_issue`, and `diagnostics` parameter on `answer_question`) in `Backend/Process_Incoming_updated.py`.
- Audience-adaptive response shaping (`BEGINNER`, `ADVANCED`, `DETAIL_QUERY`, and `response_shape`) in `Backend/Process_Incoming_updated.py` to tailor depth and style for beginner/ELI5, academic, and exact-detail questions.
- Span-constrained evidence selection (`evidence_options`), structured fallback formatting (`fallback`), and scope-narrowing safeguards (`narrow_payment_claim`) in `Backend/Process_Incoming_updated.py`.

### Changed

- Updated `TUTOR_STYLE` and prompt instructions in `Backend/Process_Incoming_updated.py` to adapt vocabulary to the target audience, distinguish teaching analogies from lecture events, and keep named categories separate from application examples.
- Updated `search_text` and `prepare_answer` in `Backend/Process_Incoming_updated.py` to strip trailing audience phrases from search terms and prioritize subject-matching passages for `DETAIL_QUERY` questions.
- Replaced `check_depth` with `check_coverage` and `style_issue` in `Backend/Process_Incoming_updated.py` to separate factual coverage from retry-only style checks, detect duplicate sentences and truncated responses (`done_reason == "length"`), and preserve verified concise drafts when exact metrics are missing.
- Updated `checked_answers` and `bullet_summary` in `Backend/Process_Incoming_updated.py` to disable thinking mode (`think=False`), handle transient retry errors when a verified draft is available, and track retry/fallback telemetry.

### Benchmarks

| Metric                       | Previous |      Latest |
| ---------------------------- | -------: | ----------: |
| Manual quality score         |    78.3% |   **87.0%** |
| Questions requiring fallback |        9 |       **1** |
| Validation retries           |       10 |       **3** |
| Model calls                  |       32 |      **25** |
| Average response time        |    9.23s |   **6.66s** |
| Total benchmark time         |  212.27s | **153.27s** |

### Dev Notes

- Reduced unnecessary answer rejection.
- Prevented rule numbers from being mistaken for invented facts.
- Improved handling of unsupported spending-limit assumptions.
- Changed retries to avoid repeating rejected answers.
- Improved responses to questions requesting missing information.
- I think this is the best I can do with the current state of my knowledge. I know answer quality can be improved with model changes and other tweaks, but I'm not sure how to implement them without making things worse. At least for now, I will stop improving the answer generation part and move on to CPU and GPU optimization. Since recent Python versions offer free-threaded builds without the GIL, I will try to parallelize the pipeline with multithreading after acquiring sufficient knowledge about it. Recent builds were completed quickly thanks to Codex and Claude, but relying solely on AI agents without having the proper knowledge is like running through a field of landmines—so I will use AI agents as a tool, not as a crutch.

---

## [0.2.0] - 2026-12-08

### Added

- Multi-session management in `Backend/study_sessions.py` (`Library`) backed by SQLite (`Backend/sessions/library.sqlite3`), supporting named sessions, chat history persistence, and per-session media/ChromaDB collection isolation.
- Whisper model and device selection (`load_whisper_model`), Ollama availability check (`ensure_ollama`), video duration tracking, and performance dashboard helpers in `Frontend/app.py`.
- Conversation history support, focused/comparison retrieval helpers, answer validation, and streaming responses (`answer_question_stream`) in `Backend/Process_Incoming_updated.py`.
- Initial `CHANGELOG.md`.

### Changed

- Updated `Backend/Create_embeddings.py` to support per-session ChromaDB collection names (`collection_name`) and manage Ollama embedding `keep_alive` lifetimes.
- Updated `Backend/Youtube_video_downloader.py` to select HTTPS streams up to 720p merged into `.mkv` and disable playlist downloads (`noplaylist`).
- Updated `.gitignore` to exclude `chroma_db/` and `sessions/`.
- Updated `README.md` with Whisper model/device notes and current project structure.

### Project Status

| Component                | Status                     |
| ------------------------ | -------------------------- |
| Information retrieval    | 🟢 Excellent for questions |
| Conversational memory    | 🟢 Working                 |
| Context retention        | 🟢 Working                 |
| Factual accuracy         | 🟡 Needs improvement       |
| Instruction following    | 🟡 Inconsistent            |
| Hallucination prevention | 🟢 Improved                |
| Response presentation    | 🟢 Improved                |

### Performance Comparison

| Test                     |  Previous |   Current |
| ------------------------ | --------: | --------: |
| Basic factual accuracy   |       6/6 |       6/6 |
| Conversational memory    |      8/14 |     10/14 |
| Hallucination prevention |      5/10 |      9/10 |
| Analytical reasoning     |       3/8 |       6/8 |
| Instruction following    |       5/8 |       5/8 |
| **Total**                | **27/46** | **36/46** |
| **Percentage**           | **58.7%** | **78.3%** |

### Dev Notes

- Focused on resolving the major limitations present in earlier versions of the project.
- Added support for creating, renaming, and deleting multiple study sessions.
- Added support for deleting individual videos from the active session.
- Added a performance dashboard to monitor RAG processing latency.
- Improved response latency; while not yet optimal, overall responsiveness is noticeably better.

---

## [0.1.1] - 2026-07-11

### Added

- Streamlit web frontend (`Frontend/app.py`) and `streamlit>=1.45.0` dependency in `pyproject.toml`.
- Expanded `README.md` with setup, usage instructions, and project structure documentation.

### Changed

- Updated backend pipeline scripts (`Backend/Video_to_MP3.py`, `Backend/Create_embeddings.py`, `Backend/Process_Incoming_updated.py`, `Backend/Youtube_video_downloader.py`) to integrate with the Streamlit frontend.

### Removed

- Removed legacy `Backend/prompt.txt` and `Backend/response.txt` files.
- Removed accidentally committed sample audio and `Backend/chroma_db/` artifacts from repository history.

---

## [0.1.0] - 2026-05-17

### Added

- Initial backend RAG pipeline:
  - `Backend/Youtube_video_downloader.py` (YouTube download via `yt-dlp`)
  - `Backend/Video_to_MP3.py` (audio extraction via `ffmpeg`)
  - `Backend/MP3_to_JSON.py` (transcription via `faster-whisper`)
  - `Backend/Create_embeddings.py` (embedding generation via Ollama `bge-m3` and indexing in ChromaDB)
  - `Backend/Process_Incoming_updated.py` (RAG retrieval and LLM inference via Ollama)
- Project configuration (`pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`, `LICENSE`, `README.md`).

