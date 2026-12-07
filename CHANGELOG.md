# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

## [0.1.1] - 2026-07-11

### Added
- Streamlit web frontend (`Frontend/app.py`) and `streamlit>=1.45.0` dependency in `pyproject.toml`.
- Expanded `README.md` with setup, usage instructions, and project structure documentation.

### Changed
- Updated backend pipeline scripts (`Backend/Video_to_MP3.py`, `Backend/Create_embeddings.py`, `Backend/Process_Incoming_updated.py`, `Backend/Youtube_video_downloader.py`) to integrate with the Streamlit frontend.

### Removed
- Removed legacy `Backend/prompt.txt` and `Backend/response.txt` files.
- Removed accidentally committed sample audio and `Backend/chroma_db/` artifacts from repository history.

## [0.1.0] - 2026-05-17

### Added
- Initial backend RAG pipeline:
  - `Backend/Youtube_video_downloader.py` (YouTube download via `yt-dlp`)
  - `Backend/Video_to_MP3.py` (audio extraction via `ffmpeg`)
  - `Backend/MP3_to_JSON.py` (transcription via `faster-whisper`)
  - `Backend/Create_embeddings.py` (embedding generation via Ollama `bge-m3` and indexing in ChromaDB)
  - `Backend/Process_Incoming_updated.py` (RAG retrieval and LLM inference via Ollama)
- Project configuration (`pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`, `LICENSE`, `README.md`).

