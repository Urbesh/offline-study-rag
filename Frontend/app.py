import streamlit as st
import sys
import os
import json
import time
import tempfile
from contextlib import contextmanager

# ---------------------------------------------------------------------------
# Path setup — make Backend importable regardless of where streamlit is run from
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_BACKEND_DIR = os.path.join(_PROJECT_ROOT, "Backend")

if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Backend imports
from Backend.Youtube_video_downloader import download_youtube_video
from Backend.Video_to_MP3 import video_to_mp3
from Backend.Create_embeddings import index_json_into_chroma, get_collection_count
from Backend.Process_Incoming_updated import answer_question

import sqlite3
import chromadb
from Backend.study_sessions import Library, collection_name

CHROMA_DIR = os.path.join(_BACKEND_DIR, "chroma_db")


# ── Whisper model caching ─────────────────────────────────────────────────
@st.cache_resource(show_spinner=False, max_entries=1)
def load_whisper_model(model_size, device):
    """Reuse the selected model across Streamlit reruns."""
    from faster_whisper import WhisperModel

    compute_type = "int8_float16" if device == "cuda" else "int8"
    return WhisperModel(model_size, device=device, compute_type=compute_type)


# ── Transcription helper ──────────────────────────────────────────────────

def video_duration(path):
    import av

    try:
        with av.open(path) as media:
            if media.duration and media.duration > 0:
                return media.duration / av.time_base
    except (OSError, ValueError):
        pass
    return None


@contextmanager
def measure(timings, stage):
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = time.perf_counter() - started


def performance_dashboard(batch, session_id):
    reports = batch["videos"]
    if not reports:
        return
    with st.expander("Processing performance", expanded=True):
        completed = sum(report["complete"] for report in reports)
        st.caption(f"Last run · {completed} of {batch['planned']} videos indexed · {batch['elapsed']:.2f} s total")
        selected = st.selectbox(
            "Video", [report["name"] for report in reports],
            key=f"report_video_{session_id}", disabled=len(reports) == 1,
        )
        report = next(item for item in reports if item["name"] == selected)
        timings = report["timings"]
        duration = report["duration"]
        elapsed = timings.get("Transcription")
        minutes, seconds = divmod(round(duration or 0), 60)
        speed = "N/A"
        if duration and elapsed and report.get("transcribed"):
            speed = f"{duration / elapsed:.1f}×"
        length, total, rate = st.columns(3)
        length.metric("Video duration", f"{minutes}:{seconds:02d}" if duration else "Unknown")
        total.metric("Processing time", f"{timings['Total']:.2f} s")
        rate.metric("Transcription speed", speed, help="Video duration divided by transcription time. 10× means one minute of video took six seconds to transcribe.")
        if "device" in report:
            st.caption(f"Whisper · {report['model']} · {report['device']} · beam size {report['beam']}")
        if not report["complete"]:
            st.warning("Processing stopped before indexing finished. Timings include work attempted.")
        stages = ["Audio extraction", "Whisper loading", "Transcription", "Ollama startup and connection", "Embedding and indexing"]
        rows = []
        for stage in stages:
            if stage in timings:
                value = f"{timings[stage]:.3f} s"
            else:
                value = report["skipped"].get(stage, "Not reached")
            rows.append({"Stage": stage, "Time or status": value})
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption("Whisper loading includes cache lookup and any first-time download. Transcription includes saving the transcript.")


def ensure_ollama():
    """Start Ollama locally if it is offline."""
    import shutil
    import subprocess
    import requests

    def ready():
        try:
            return requests.get("http://127.0.0.1:11434/api/version", timeout=1).ok
        except requests.RequestException:
            return False

    if ready():
        return
    executable = shutil.which("ollama") or os.path.expanduser(
        r"~\AppData\Local\Programs\Ollama\ollama.exe"
    )
    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:11434"
    with st.spinner("Starting Ollama…"):
        process = subprocess.Popen(
            [executable, "serve"], env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if ready():
                return
            if process.poll() is not None:
                break
            time.sleep(0.5)
    raise RuntimeError("Ollama failed to start. Run ollama serve in PowerShell to see the startup error.")


def transcribe_audio(mp3_path, model, beam_size):
    """Transcribe a single MP3 file and save the JSON transcript."""
    file_name = os.path.basename(mp3_path)
    base_name = os.path.splitext(file_name)[0]
    json_path = os.path.join(TRANSCRIPTS_DIR, f"{base_name}.json")

    if os.path.exists(json_path):
        return json_path  # already transcribed

    segments, info = model.transcribe(mp3_path, task="translate", beam_size=beam_size)

    transcription_data = {
        "file_name": file_name,
        "detected_language": info.language,
        "language_probability": info.language_probability,
        "segments": [],
    }
    full_text = []
    for segment in segments:
        seg_text = segment.text.strip()
        transcription_data["segments"].append(
            {"start": segment.start, "end": segment.end, "text": seg_text}
        )
        full_text.append(seg_text)

    transcription_data["text"] = " ".join(full_text)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(transcription_data, f, ensure_ascii=False, indent=4)

    return json_path


# ═══════════════════════════════════════════════════════════════════════════
# PAGE CONFIG & THEME
# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Study RAG — Video Lecture Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── Import Google Font ─────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Base overrides ─────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Sidebar styling ────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%);
    border-right: 1px solid rgba(139, 92, 246, 0.15);
}

section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e2e8f0;
}

/* ── Chat message styling ───────────────────────────────────────────── */
[data-testid="stChatMessage"] {
    border-radius: 16px;
    border: 1px solid rgba(139, 92, 246, 0.1);
    backdrop-filter: blur(12px);
    margin-bottom: 1rem;
    padding: 1rem 1.25rem;
}

/* ── Source citation pills ──────────────────────────────────────────── */
.source-pill {
    display: inline-block;
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.15), rgba(59, 130, 246, 0.15));
    border: 1px solid rgba(139, 92, 246, 0.25);
    border-radius: 20px;
    padding: 4px 14px;
    margin: 3px 4px;
    font-size: 0.78rem;
    color: #c4b5fd;
    font-weight: 500;
    letter-spacing: 0.01em;
}

/* ── Status / expander styling ──────────────────────────────────────── */
[data-testid="stExpander"] {
    border: 1px solid rgba(139, 92, 246, 0.2);
    border-radius: 12px;
    background: rgba(15, 15, 26, 0.4);
}

/* ── Metric styling ─────────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.08), rgba(59, 130, 246, 0.08));
    border: 1px solid rgba(139, 92, 246, 0.15);
    border-radius: 12px;
    padding: 1rem;
}

/* ── Primary button ─────────────────────────────────────────────────── */
.stButton > button[kind="primary"],
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    letter-spacing: 0.02em;
    transition: all 0.25s ease;
}

/* ── Welcome header gradient ────────────────────────────────────────── */
.welcome-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
}
.welcome-header h1 {
    background: linear-gradient(135deg, #8b5cf6 0%, #6366f1 40%, #3b82f6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.2rem;
    font-weight: 700;
    margin-bottom: 0.3rem;
}
.welcome-header p {
    color: #94a3b8;
    font-size: 1.05rem;
    font-weight: 400;
}

/* ── Divider ────────────────────────────────────────────────────────── */
.sidebar-divider {
    border: none;
    border-top: 1px solid rgba(139, 92, 246, 0.18);
    margin: 1.2rem 0;
}

/* ── Status badge ───────────────────────────────────────────────────── */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
}
.status-badge.ready {
    background: rgba(34, 197, 94, 0.12);
    color: #4ade80;
    border: 1px solid rgba(34, 197, 94, 0.25);
}
.status-badge.empty {
    background: rgba(250, 204, 21, 0.1);
    color: #fbbf24;
    border: 1px solid rgba(250, 204, 21, 0.25);
}
</style>
""",
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════
# SESSION STATE INIT
# ═══════════════════════════════════════════════════════════════════════════
library = Library(_BACKEND_DIR)
names = library.names()
state = st.session_state
if "next_session" in state:
    state.session_picker = state.pop("next_session")
if state.get("session_picker") not in names:
    state.session_picker = next(iter(names))


def choose_session(target):
    state.next_session = target
    state.pop("pending_delete", None)
    st.rerun()


def save_session(name, current=None):
    try:
        choose_session(library.save_name(name, current))
    except sqlite3.IntegrityError:
        st.error("That session name is already in use.")
    except ValueError as error:
        st.error(str(error))


if "processing" not in st.session_state:
    st.session_state.processing = False


# ═══════════════════════════════════════════════════════════════════════════
# HELPER: count processed items
# ═══════════════════════════════════════════════════════════════════════════
def _count_files(directory, ext):
    """Count files with a given extension in a directory."""
    if not os.path.isdir(directory):
        return 0
    return len([f for f in os.listdir(directory) if f.lower().endswith(ext)])


def _get_processed_videos():
    """Return list of transcript basenames already in the transcripts folder."""
    if not os.path.isdir(TRANSCRIPTS_DIR):
        return []
    return sorted(
        [os.path.splitext(f)[0] for f in os.listdir(TRANSCRIPTS_DIR) if f.endswith(".json")]
    )


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🎓 Study RAG")
    st.caption("Your offline video lecture assistant")

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    sid = st.selectbox("Study session", list(names), format_func=names.get, key="session_picker")
    if state.get("active_session") != sid:
        state.pop("pending_delete", None)
        state.active_session = sid
    collection = collection_name(sid)
    root = library.root(sid)
    groups = library.files(sid)
    VIDEOS_DIR = str(root / "Videos")
    AUDIOS_DIR = str(root / "audios")
    TRANSCRIPTS_DIR = str(root / "transcripts")
    state.chat_history = library.history(sid)

    with st.expander("New session"):
        with st.form("create_session", clear_on_submit=True):
            new_name = st.text_input("Session name", max_chars=80)
            if st.form_submit_button("Create session"):
                save_session(new_name)

    with st.expander("Manage session"):
        with st.form("rename_" + sid):
            edited_name = st.text_input("Rename session", value=names[sid], max_chars=80)
            if st.form_submit_button("Save name"):
                save_session(edited_name, sid)
        if st.button("Delete session", disabled=len(names) == 1, key="delete_" + sid):
            state.pending_delete = (sid, None)
        if len(names) == 1:
            st.caption("Create another session before deleting this one.")

    if groups:
        with st.expander("Videos in this session"):
            for title, paths in sorted(groups.items()):
                st.text(title)
                st.caption(", ".join(path.suffix for path in paths))
                if st.button("Delete video", key=f"remove_{sid}_{title}"):
                    state.pending_delete = (sid, title)

    if state.get("pending_delete"):
        target, title = state.pending_delete
        if target == sid:
            if title is None:
                st.warning(f"Permanently delete {names[sid]} with all videos, audio, transcripts, embeddings and chat history?")
            else:
                st.warning(f"Permanently delete {title}, including all matching video formats, audio, transcript and embeddings? Past chats will remain.")
            if st.button("Confirm permanent deletion", type="primary", key=f"confirm_{sid}_{title}"):
                try:
                    library.remove(sid, chromadb.PersistentClient(path=CHROMA_DIR), title)
                    state.pop(f"performance_{sid}", None)
                except Exception as error:
                    st.error(f"Cleanup incomplete. Retry deletion. {error}")
                    st.stop()
                state.upload_version = state.get("upload_version", 0) + 1
                choose_session(sid if title is not None else next(iter(library.names())))
            if st.button("Cancel deletion"):
                state.pop("pending_delete")
                st.rerun()

    # ── Database status ───────────────────────────────────────────────
    try:
        doc_count = get_collection_count(CHROMA_DIR, collection)
    except Exception:
        doc_count = 0

    processed_videos = _get_processed_videos()

    if doc_count > 0:
        st.markdown(
            f'<span class="status-badge ready">● Database Ready</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<span class="status-badge empty">○ No Data Yet</span>',
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns(2)
    col1.metric("Chunks", f"{doc_count:,}")
    col2.metric("Videos", len(processed_videos))

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # ── 1. YouTube Download ───────────────────────────────────────────
    st.markdown("### ⬇️ Add from YouTube")
    yt_url = st.text_input(
        "YouTube URL", key="url_" + sid,
        placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed",
    )
    btn_download = st.button("⬇️  Download Video", use_container_width=True, disabled=st.session_state.processing)

    if btn_download and yt_url:
        st.session_state.processing = True
        with st.status("Downloading YouTube video…", expanded=True) as status:
            try:
                st.write("🔗 Connecting to YouTube…")

                # Progress hook for yt-dlp
                progress_bar = st.progress(0, text="Starting download…")

                def _yt_progress(d):
                    if d["status"] == "downloading":
                        total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                        downloaded = d.get("downloaded_bytes", 0)
                        if total > 0:
                            pct = downloaded / total
                            progress_bar.progress(
                                min(pct, 1.0),
                                text=f"Downloading… {pct:.0%}",
                            )
                    elif d["status"] == "finished":
                        progress_bar.progress(1.0, text="Download complete ✓")

                video_path = download_youtube_video(yt_url, VIDEOS_DIR, progress_hook=_yt_progress)
                status.update(label="✅ Video downloaded!", state="complete")
                st.toast(f"Downloaded: {os.path.basename(video_path)}", icon="✅")
            except Exception as e:
                status.update(label="❌ Download failed", state="error")
                st.error(f"Error: {e}")
        st.session_state.processing = False

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # ── 2. Local File Upload ──────────────────────────────────────────
    st.markdown("### 📁 Upload Local Video")
    uploaded_file = st.file_uploader(
        "Upload video file", key=f"upload_{sid}_{state.get('upload_version', 0)}",
        type=["mp4", "webm", "mkv"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        save_path = os.path.join(VIDEOS_DIR, os.path.basename(uploaded_file.name))
        if not os.path.exists(save_path):
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.toast(f"Saved: {uploaded_file.name}", icon="📁")

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # ── 3. Process Pipeline ───────────────────────────────────────────
    st.markdown("### ⚙️ Process Videos")
    st.caption("Convert → Transcribe → Embed")

    model_size = st.selectbox("Whisper model", ("small", "large-v3"))
    st.caption("small loads faster. large-v3 prioritizes accuracy.")
    whisper_device_label = st.selectbox(
        "Transcription device", ("Auto (prefer NVIDIA GPU)", "NVIDIA GPU", "CPU")
    )
    beam_size = 1 if model_size == "small" else 5

    # Gather un-processed videos
    video_files = []
    if os.path.isdir(VIDEOS_DIR):
        video_files = [
            f
            for f in os.listdir(VIDEOS_DIR)
            if f.lower().endswith((".mp4", ".webm", ".mkv"))
        ]

    pending = []
    try:
        session_index = chromadb.PersistentClient(path=CHROMA_DIR).get_or_create_collection(name=collection)
        for vf in video_files:
            transcript = os.path.splitext(vf)[0] + ".json"
            path = os.path.join(TRANSCRIPTS_DIR, transcript)
            if not os.path.isfile(path):
                pending.append(vf)
                continue
            with open(path, encoding="utf-8") as saved:
                segments = json.load(saved)["segments"]
            expected = sum(bool(segment.get("text", "").strip()) for segment in segments)
            indexed = session_index.get(where={"file_name": transcript}, include=[])["ids"]
            if not expected or len(indexed) < expected:
                pending.append(vf)
    except Exception as error:
        st.error(f"Unable to check the session index: {error}")
        st.stop()
    video_files = pending
    unprocessed_count = len(pending)

    if unprocessed_count > 0:
        st.info(f"**{unprocessed_count}** video(s) ready to process")
    elif processed_videos:
        st.success("All videos are processed ✓")
    else:
        st.warning("No videos found. Download or upload one first.")

    btn_process = st.button(
        "🚀  Process All Videos",
        use_container_width=True,
        disabled=st.session_state.processing or unprocessed_count == 0,
    )

    if btn_process:
        st.session_state.processing = True

        started = time.perf_counter()
        batch = {"videos": [], "planned": len(video_files)}
        whisper_model = None
        processing_failed = False

        try:
            overall_progress = st.progress(0, text="Starting pipeline…")
            total_videos = len(video_files)

            for idx, vf in enumerate(video_files):
                video_path = os.path.join(VIDEOS_DIR, vf)
                base = os.path.splitext(vf)[0]
                safe_base = "".join(c for c in base if c not in r'<>:"/\|?*')

                overall_pct = idx / total_videos
                overall_progress.progress(overall_pct, text=f"Processing {idx + 1}/{total_videos}: {vf[:40]}…")

                report = {
                    "name": vf, "duration": video_duration(video_path),
                    "timings": {}, "skipped": {}, "complete": False,
                }
                batch["videos"].append(report)
                timings = report["timings"]
                with measure(timings, "Total"), st.status(f"Processing: {vf[:50]}…", expanded=True) as file_status:
                    # Step 1 — Audio extraction
                    mp3_path = os.path.join(AUDIOS_DIR, f"{safe_base}.mp3")
                    if not os.path.exists(mp3_path):
                        st.write("🎵 Extracting audio with ffmpeg…")
                        try:
                            with measure(timings, "Audio extraction"):
                                mp3_path = video_to_mp3(video_path, AUDIOS_DIR)
                            st.write("✅ Audio extracted")
                        except Exception as e:
                            st.error(f"ffmpeg error: {e}")
                            file_status.update(label=f"❌ Failed: {vf[:40]}", state="error")
                            processing_failed = True
                            continue
                    else:
                        report["skipped"]["Audio extraction"] = "Reused audio"
                        st.write("✅ Audio already exists — skipped")

                    # Step 2 — Transcription
                    json_out = os.path.join(TRANSCRIPTS_DIR, f"{safe_base}.json")
                    if not os.path.exists(json_out):
                        st.write("🗣️ Transcribing with Whisper (this takes a while)…")
                        try:
                            if whisper_model is None:
                                st.write(f"Loading Whisper {model_size}. First use may download the model.")
                                with measure(timings, "Whisper loading"):
                                    if whisper_device_label == "CPU":
                                        whisper_model = load_whisper_model(model_size, "cpu")
                                        st.write("Whisper is using the CPU.")
                                    else:
                                        try:
                                            whisper_model = load_whisper_model(model_size, "cuda")
                                        except Exception as gpu_error:
                                            if whisper_device_label == "NVIDIA GPU":
                                                raise
                                            st.warning(f"Whisper could not load on CUDA and will use the CPU. {gpu_error}")
                                            whisper_model = load_whisper_model(model_size, "cpu")
                                        else:
                                            st.write("Whisper is using the NVIDIA GPU.")
                            else:
                                report["skipped"]["Whisper loading"] = "Already loaded"
                            report["device"] = "NVIDIA GPU" if whisper_model.model.device == "cuda" else "CPU"
                            report["model"] = model_size
                            report["beam"] = beam_size
                            with measure(timings, "Transcription"):
                                json_out = transcribe_audio(mp3_path, whisper_model, beam_size)
                            report["transcribed"] = True
                            st.write("✅ Transcript saved")
                        except Exception as e:
                            st.error(f"Whisper error: {e}")
                            import traceback
                            st.code(traceback.format_exc(), language="text")
                            file_status.update(label=f"❌ Failed: {vf[:40]}", state="error")
                            processing_failed = True
                            if whisper_model is None:
                                break
                            continue
                    else:
                        report["skipped"]["Whisper loading"] = "Skipped"
                        report["skipped"]["Transcription"] = "Reused transcript"
                        st.write("✅ Transcript already exists — skipped")

                    # Step 3 — Embeddings
                    st.write("📊 Generating embeddings and storing in ChromaDB…")
                    try:
                        with measure(timings, "Ollama startup and connection"):
                            ensure_ollama()
                        with measure(timings, "Embedding and indexing"):
                            chunks_added = index_json_into_chroma(json_out, CHROMA_DIR, collection)
                        if not chunks_added:
                            raise RuntimeError('No embeddings returned. Check the bge-m3 model.')
                        st.write(f"✅ {chunks_added} chunks indexed")
                    except Exception as e:
                        st.error(f"Embedding failed. Check Ollama on port 11434 and the bge-m3 model, then retry Process All Videos. Your transcript is saved. {e}")
                        file_status.update(label=f"❌ Failed: {vf[:40]}", state="error")
                        processing_failed = True
                        continue

                    report["complete"] = True
                    file_status.update(label=f"✅ Done: {vf[:50]}", state="complete")
        except Exception as e:
            st.error(f"Pipeline failed unexpectedly: {e}")
            import traceback
            st.code(traceback.format_exc(), language="text")
            processing_failed = True
        finally:
            batch["elapsed"] = time.perf_counter() - started
            state[f"performance_{sid}"] = batch
            st.session_state.processing = False

        if processing_failed:
            st.error("Processing ended with errors. Check the details above.")
        else:
            overall_progress.progress(1.0, text="Pipeline complete ✓")
            st.toast("All videos processed!", icon="🎉")
            st.rerun()

    # ── Footer ────────────────────────────────────────────────────────
    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    st.caption("Built with Streamlit · Runs 100% locally")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN AREA — CHAT INTERFACE
# ═══════════════════════════════════════════════════════════════════════════

if state.get(f"performance_{sid}"):
    performance_dashboard(state[f"performance_{sid}"], sid)




def show_trace(trace):
    st.caption(f"{trace['mode'].title()} · Retrieval {trace['retrieval_s']:.2f}s · "
               f"Generation {trace['generation_s']:.2f}s · Total {trace['total_s']:.2f}s")
    st.caption(f"{trace['calls']} model calls · {trace['retries']} retries · "
               f"{trace['fallbacks']} fallbacks · {len(trace['issues'])} validation issues")
    for issue in trace["issues"]:
        st.text(f"Attempt {issue['attempt']} · {issue['item']} · {issue['reason']}")


# Only enable diagnostics on an explicitly launched, loopback-only server.
developer_mode = (
    "--developer" in sys.argv[1:]
    and st.get_option("server.address") == "127.0.0.1"
)
if developer_mode:
    with st.expander("Developer tools · Answer diagnostics"):
        st.caption("Latest answer in this session")
        trace_box = st.container()

suggested = None
# Welcome header (only when chat is empty)
if not st.session_state.chat_history:
    st.markdown(
        """
    <div class="welcome-header">
        <h1>Study RAG</h1>
        <p>Ask anything about your video lectures — powered by local AI</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Suggestion chips
    st.markdown("")
    cols = st.columns(3)
    suggestions = [
        "📝 Summarise this course",
        "🔑 What are the key concepts?",
        "📖 Explain the fundamentals",
    ]
    for i, suggestion in enumerate(suggestions):
        if cols[i].button(suggestion, use_container_width=True, key=f"sug_{i}"):
            # Strip emoji prefix for the actual query
            query_text = suggestion.split(" ", 1)[1] if " " in suggestion else suggestion
            suggested = query_text

# ── Render chat history ───────────────────────────────────────────────
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Lecture references"):
                for source in msg["sources"]:
                    st.text(source)

# ── Chat input ────────────────────────────────────────────────────────
user_input = st.chat_input("Ask a question about your lectures…", key="chat_" + sid) or suggested

if user_input:
    # Add user message
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(user_input)

    # Check if database has data
    try:
        count = get_collection_count(CHROMA_DIR, collection)
    except Exception:
        count = 0

    if count == 0:
        no_data_msg = "⚠️ The knowledge base is empty. Please add and process some videos first using the sidebar."
        st.session_state.chat_history.append(
            {"role": "assistant", "content": no_data_msg}
        )
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(no_data_msg)
    else:
        # Display the checked response
        with st.chat_message("assistant", avatar="🤖"):
            try:
                ensure_ollama()
                with st.spinner("Checking the answer against your lecture…"):
                    if developer_mode:
                        state["trace_"+sid] = {}
                    full_response, sources = answer_question(
                        user_input, CHROMA_DIR, collection, history=state.chat_history[:-1], diagnostics=state["trace_"+sid] if developer_mode else None
                    )
                st.markdown(full_response)

                # Deduplicate sources
                unique_sources = list(dict.fromkeys(sources))

                if unique_sources:
                    with st.expander("Lecture references"):
                        for source in unique_sources:
                            st.text(source)

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": full_response,
                        "sources": unique_sources,
                    }
                )
            except Exception as e:
                error_msg = f"❌ Error generating response: {e}\n\nMake sure **Ollama** is running with `qwen3:8b` and `bge-m3` models loaded."
                st.error(error_msg)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": error_msg}
                )

    library.append(sid, state.chat_history[-2:])

if developer_mode:
    with trace_box:
        if state.get("trace_"+sid):
            show_trace(state["trace_"+sid])
        else:
            st.caption("Ask a question to collect timings.")
