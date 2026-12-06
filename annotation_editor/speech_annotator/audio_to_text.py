"""
audio_to_text.py
================
Automatic Nepali speech annotation for the NSL video dataset.

What it does each time it runs:
  1. Reads  nsl_videos_annotations/main.json  -> list of videos already annotated.
  2. Walks  nsl_videos_from_internet/  and finds every video that is NOT in that list.
  3. For each pending video, one at a time:
       - decodes its audio (16 kHz mono) into memory,
       - transcribes it with faster-whisper (Nepali, word-level timestamps),
       - writes the result into the annotation JSON of that video's sub-folder,
       - marks the video as done in main.json,
       - frees the audio from RAM, then moves to the next video.

Folder layout
-------------
nsl_videos_from_internet/
    Bloomlibrary_videos/*.mp4
    YT/Basic sign to learn/*.mp4
    ...
nsl_videos_annotations/
    main.json                               <- progress + approval lists
    Bloomlibrary_videos.json                <- one file per video sub-folder
    YT/Basic sign to learn.json             (mirrors the video folder tree)
    ...

Crash safety
------------
Every JSON write goes: write to "<file>.tmp" -> flush + fsync -> keep the old
file as "<file>.bak" -> atomically swap the new file into place (os.replace).
The old file is only gone once the new one is fully on disk, so stopping the
script at any moment (Ctrl+C, power cut) never leaves a half-written JSON.

The per-folder annotation file is saved BEFORE main.json is updated, so the
worst case after a crash is that one video gets transcribed again; its entry
is then replaced, never duplicated.

Usage
-----
    python audio_to_text.py                     # process everything pending
    python audio_to_text.py --limit 5           # only 5 videos this run
    python audio_to_text.py --model medium      # smaller/faster model
    python audio_to_text.py --retry-failed      # retry videos that errored before
    python audio_to_text.py --dry-run           # just list what would be processed
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent      # <repo>/annotation_editor/speech_annotator
APP_DIR = HERE.parent                       # <repo>/annotation_editor (shared by both apps)

# Where the videos / annotations live is per computer, so it is kept in
# settings.json (not committed to git). Missing file -> these defaults.
SETTINGS_JSON = APP_DIR / "settings.json"
DEFAULT_VIDEOS_DIR = APP_DIR / "nsl_videos_from_internet"
DEFAULT_ANNOTATIONS_DIR = APP_DIR / "nsl_videos_annotations"

VIDEOS_DIR = DEFAULT_VIDEOS_DIR
ANNOTATIONS_DIR = DEFAULT_ANNOTATIONS_DIR
MAIN_JSON = ANNOTATIONS_DIR / "main.json"


def _resolve(p) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (APP_DIR / p).resolve()


def load_settings() -> dict:
    try:
        with open(SETTINGS_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return {}


def save_settings(**changes) -> None:
    """Remember folders for next time (e.g. save_settings(videos_dir=...))."""
    data = load_settings()
    data.update({k: str(v) for k, v in changes.items()})
    with open(SETTINGS_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def configure(videos_dir=None, annotations_dir=None) -> None:
    """Point the module at the given folders (others keep their value)."""
    global VIDEOS_DIR, ANNOTATIONS_DIR, MAIN_JSON
    if videos_dir:
        VIDEOS_DIR = _resolve(videos_dir)
    if annotations_dir:
        ANNOTATIONS_DIR = _resolve(annotations_dir)
        MAIN_JSON = ANNOTATIONS_DIR / "main.json"


_s = load_settings()
configure(_s.get("videos_dir"), _s.get("annotations_dir"))
del _s

SCHEMA_VERSION = 1
LANGUAGE = "ne"
SAMPLE_RATE = 16000  # whisper expects 16 kHz mono

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".flv", ".3gp"}
# Folders inside nsl_videos_from_internet that are not videos (e.g. extracted audio)
SKIP_DIR_NAMES = {"audio"}
SKIP_FILE_NAMES = {".gitkeep", "desktop.ini", "thumbs.db"}

# Words / segments under these thresholds get flagged so the reviewer looks at them first
LOW_WORD_PROB = 0.5
LOW_SEGMENT_LOGPROB = -1.0
HIGH_NO_SPEECH_PROB = 0.6

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def long_path(p: Path) -> str:
    """Windows paths > 260 chars need the \\\\?\\ prefix to be opened."""
    s = str(p.resolve())
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        s = "\\\\?\\" + s
    return s


def atomic_write_json(path: Path, data) -> None:
    """Write new file first, then swap it in. Old file is kept as .bak."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    bak = path.with_name(path.name + ".bak")

    with open(long_path(tmp), "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())

    # Sanity check: the new file must parse before we touch the old one.
    with open(long_path(tmp), "r", encoding="utf-8") as f:
        json.load(f)

    # On Windows the swap fails with "Access is denied" while another program
    # (editor, antivirus, the review app reading it) has the file open for a
    # moment, so retry for up to ~15 s instead of crashing.
    for attempt in range(60):
        try:
            if path.exists():
                shutil.copy2(long_path(path), long_path(bak))
            os.replace(long_path(tmp), long_path(path))  # atomic on NTFS / POSIX
            return
        except PermissionError:
            if attempt == 59:
                raise
            time.sleep(0.25)


@contextmanager
def annotations_lock(timeout: float = 60.0):
    """Cross-process lock so audio_to_text.py and review_app.py never write the
    annotation files at the same moment (both read-modify-write under it)."""
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    lock = ANNOTATIONS_DIR / ".lock"
    t0 = time.time()
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:  # a lock left behind by a crashed process
                if time.time() - os.path.getmtime(lock) > 120:
                    os.remove(lock)
                    continue
            except FileNotFoundError:
                continue
            if time.time() - t0 > timeout:
                raise TimeoutError(f"annotations folder is locked ({lock})")
            time.sleep(0.05)
    try:
        yield
    finally:
        os.close(fd)
        try:
            os.remove(lock)
        except FileNotFoundError:
            pass


def update_main(change) -> dict:
    """Load main.json fresh from disk, apply change(main), save. Never overwrites
    lists another program (the review app) changed in the meantime."""
    with annotations_lock():
        main = load_main()
        change(main)
        save_main(main)
        return main


def load_json(path: Path, default):
    """Load JSON; if the main file is broken, fall back to the .bak copy."""
    for candidate in (path, path.with_name(path.name + ".bak")):
        if candidate.exists():
            try:
                with open(long_path(candidate), "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                print(f"[warn] could not read {candidate.name}: {e}")
    return default


# --------------------------------------------------------------------------- #
# main.json  (progress + approval lists)
# --------------------------------------------------------------------------- #
def empty_main() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "description": (
            "audio_annotated: videos the speech-to-text step has finished. "
            "approved: videos whose annotations were checked, edited and approved by a human. "
            "failed: videos the speech-to-text step could not process (with the error). "
            "Every entry is the video path relative to nsl_videos_from_internet/ (= video_id)."
        ),
        "videos_root": "nsl_videos_from_internet",
        "annotations_root": "nsl_videos_annotations",
        "audio_annotated": [],
        "approved": [],
        "failed": {},
        "updated_at": now_iso(),
    }


def load_main() -> dict:
    main = load_json(MAIN_JSON, None) or empty_main()
    base = empty_main()
    for k, v in base.items():
        main.setdefault(k, v)
    return main


def save_main(main: dict) -> None:
    main["updated_at"] = now_iso()
    atomic_write_json(MAIN_JSON, main)


# --------------------------------------------------------------------------- #
# Video discovery
# --------------------------------------------------------------------------- #
def video_id_of(path: Path) -> str:
    """Stable id = path relative to the videos folder, with forward slashes."""
    return path.relative_to(VIDEOS_DIR).as_posix()


def is_video_file(path: Path) -> bool:
    if path.name.lower() in SKIP_FILE_NAMES:
        return False
    ext = path.suffix.lower()
    if ext in VIDEO_EXTS:
        return True
    # Some downloaded files lost their extension because the name got cut off
    # at the filesystem limit. Treat extension-less files as possible videos;
    # if they are not, decoding fails and they land in "failed".
    return ext == "" or not ext[1:].isascii() or len(ext) > 6


def find_videos() -> list[Path]:
    videos = []
    for dirpath, dirnames, filenames in os.walk(VIDEOS_DIR):
        dirnames[:] = sorted(d for d in dirnames if d.lower() not in SKIP_DIR_NAMES)
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if is_video_file(p):
                videos.append(p)
    return videos


def annotation_file_for(video: Path) -> Path:
    """One annotation JSON per video sub-folder, mirroring the folder tree."""
    rel_folder = video_folder_of(video)
    if rel_folder == "":
        return ANNOTATIONS_DIR / "_root.json"
    return ANNOTATIONS_DIR / (rel_folder + ".json")


def video_folder_of(video: Path) -> str:
    vid = video_id_of(video)
    return vid.rsplit("/", 1)[0] if "/" in vid else ""


def video_name_of(video: Path) -> str:
    return video_id_of(video).rsplit("/", 1)[-1]


# --------------------------------------------------------------------------- #
# Per-folder annotation file
# --------------------------------------------------------------------------- #
def load_folder_annotations(ann_path: Path, video: Path) -> dict:
    data = load_json(ann_path, None)
    if data is None:
        rel_folder = video_folder_of(video)
        data = {
            "schema_version": SCHEMA_VERSION,
            "source_folder": rel_folder,
            "videos": [],
        }
    data.setdefault("videos", [])
    return data


def upsert_video_entry(data: dict, entry: dict) -> None:
    """Replace the entry with the same video_id (if any), else append."""
    vids = data["videos"]
    for i, old in enumerate(vids):
        if old.get("video_id") == entry["video_id"]:
            # Never silently throw away human review work.
            if old.get("review", {}).get("status") in ("edited", "approved"):
                entry["previous_reviewed_version"] = old
            vids[i] = entry
            return
    vids.append(entry)
    vids.sort(key=lambda v: v.get("file_name", ""))


# --------------------------------------------------------------------------- #
# Transcription
# --------------------------------------------------------------------------- #
def pick_device(requested: str) -> tuple[str, str]:
    import ctranslate2

    if requested == "auto":
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    else:
        device = requested
    compute_type = "float16" if device == "cuda" else "int8"
    return device, compute_type


def load_model(model_name: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel

    # Prefer a locally downloaded copy (see download_model.sh) over the HF cache.
    local = HERE / "whisper_models" / f"faster-whisper-{model_name}"
    if (local / "model.bin").exists():
        model_name = str(local)

    print(f"Loading Whisper model '{model_name}' on {device} ({compute_type}) ...")
    t = time.time()
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    print(f"Model ready in {time.time() - t:.1f}s")
    return model


def decode_audio(video: Path):
    """Decode the video's audio track to a 16 kHz mono float32 numpy array."""
    # Own decoder (instead of faster_whisper.decode_audio) so it works with any PyAV version.
    import av
    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    chunks = []
    # Open through a file handle so very long (Unicode) Windows paths work.
    with open(long_path(video), "rb") as f, av.open(f, mode="r") as container:
        if not container.streams.audio:
            raise ValueError("video has no audio track")
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            frame.pts = None
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    del resampler
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(chunks).astype(np.float32) / 32768.0
    del chunks
    return audio


def r3(x) -> float | None:
    return None if x is None else round(float(x), 3)


def transcribe_video(model, video: Path, model_info: dict, args) -> dict:
    audio = decode_audio(video)
    duration = len(audio) / SAMPLE_RATE

    try:
        t0 = time.time()
        segments_iter, info = model.transcribe(
            audio,
            language=LANGUAGE,
            task="transcribe",
            word_timestamps=True,
            beam_size=args.beam_size,
            vad_filter=args.vad,
            condition_on_previous_text=False,  # reduces repeated-text hallucination
        )

        segments, words = [], []
        for seg in segments_iter:  # generator: real work happens here
            seg_words = []
            for w in seg.words or []:
                wd = {
                    "index": len(words),
                    "word": w.word.strip(),
                    "start": r3(w.start),
                    "end": r3(w.end),
                    "probability": r3(w.probability),
                    "segment_id": len(segments),
                    "low_confidence": bool((w.probability or 0) < LOW_WORD_PROB),
                }
                if not wd["word"]:
                    continue
                words.append(wd)
                seg_words.append(wd["index"])

            segments.append(
                {
                    "id": len(segments),
                    "start": r3(seg.start),
                    "end": r3(seg.end),
                    "text": seg.text.strip(),
                    "word_indices": seg_words,
                    "avg_logprob": r3(seg.avg_logprob),
                    "no_speech_prob": r3(seg.no_speech_prob),
                    "compression_ratio": r3(seg.compression_ratio),
                    "low_confidence": bool(
                        seg.avg_logprob < LOW_SEGMENT_LOGPROB
                        or seg.no_speech_prob > HIGH_NO_SPEECH_PROB
                    ),
                }
            )
        elapsed = time.time() - t0
    finally:
        # Free the decoded audio right away; it can be hundreds of MB for long videos.
        del audio
        gc.collect()

    full_text = " ".join(s["text"] for s in segments if s["text"]).strip()
    n_low = sum(1 for w in words if w["low_confidence"])

    return {
        "video_id": video_id_of(video),
        "file_name": video_name_of(video),
        "relative_path": video_id_of(video),
        "duration_sec": r3(duration),
        "has_speech": bool(words),
        "language": info.language,
        "language_probability": r3(info.language_probability),
        "full_text": full_text,
        "words": words,
        "segments": segments,
        "stats": {
            "word_count": len(words),
            "segment_count": len(segments),
            "low_confidence_word_count": n_low,
            "mean_word_probability": r3(
                sum(w["probability"] or 0 for w in words) / len(words)
            ) if words else None,
            "processing_time_sec": r3(elapsed),
        },
        "asr": {
            **model_info,
            "beam_size": args.beam_size,
            "vad_filter": args.vad,
            "transcribed_at": now_iso(),
        },
        "review": {
            # auto -> edited -> approved   (set by the review/annotation app)
            "status": "auto",
            "corrected_full_text": None,
            "corrected_words": None,
            "reviewer": None,
            "reviewed_at": None,
            "notes": "",
        },
    }


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def is_environment_error(e: Exception) -> bool:
    """CUDA / library / out-of-memory problems: stop the run instead of blaming the video."""
    msg = str(e).lower()
    keys = ("libcublas", "libcudnn", "cuda", "cudnn", "cublas", "cannot be loaded",
            "out of memory", "is not found or cannot be loaded")
    return isinstance(e, (RuntimeError, OSError, MemoryError)) and any(k in msg for k in keys)


def parse_args():
    p = argparse.ArgumentParser(description="Auto-transcribe NSL videos (Nepali) into JSON annotations.")
    p.add_argument("--model", default="large-v3",
                   help="faster-whisper model name or local path (default: large-v3). "
                        "Use 'medium' or 'small' for faster CPU runs.")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--compute-type", default=None,
                   help="Override compute type (default: float16 on cuda, int8 on cpu).")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--no-vad", dest="vad", action="store_false",
                   help="Disable voice-activity filtering (on by default; skips silent parts).")
    p.add_argument("--limit", type=int, default=0, help="Process at most N videos this run.")
    p.add_argument("--retry-failed", action="store_true", help="Also retry videos listed under 'failed'.")
    p.add_argument("--dry-run", action="store_true", help="Only list pending videos.")
    p.add_argument("--videos-dir", default=None,
                   help="Folder with the videos (default: settings.json, else <repo>/annotation_editor/nsl_videos_from_internet).")
    p.add_argument("--annotations-dir", default=None,
                   help="Folder for the annotation JSONs (default: settings.json, else <repo>/annotation_editor/nsl_videos_annotations).")
    p.add_argument("--save-settings", action="store_true",
                   help="Remember --videos-dir / --annotations-dir in settings.json for next runs.")
    return p.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    configure(args.videos_dir, args.annotations_dir)
    if args.save_settings:
        changes = {}
        if args.videos_dir:
            changes["videos_dir"] = VIDEOS_DIR
        if args.annotations_dir:
            changes["annotations_dir"] = ANNOTATIONS_DIR
        save_settings(**changes)
    print(f"Videos folder:      {VIDEOS_DIR}")
    print(f"Annotations folder: {ANNOTATIONS_DIR}")

    if not VIDEOS_DIR.is_dir():
        print(f"Videos folder not found: {VIDEOS_DIR}")
        return 1
    ANNOTATIONS_DIR.mkdir(exist_ok=True)

    main_data = load_main()
    done = set(main_data["audio_annotated"])
    failed = main_data["failed"]

    all_videos = find_videos()
    pending = [
        v for v in all_videos
        if video_id_of(v) not in done and (args.retry_failed or video_id_of(v) not in failed)
    ]
    if args.limit > 0:
        pending = pending[: args.limit]

    print(f"Videos found: {len(all_videos)} | already annotated: {len(done)} | "
          f"failed earlier: {len(failed)} | to process now: {len(pending)}")

    if args.dry_run or not pending:
        for v in pending:
            print("  -", video_id_of(v))
        if not MAIN_JSON.exists():
            save_main(main_data)
        return 0

    device, compute_type = pick_device(args.device)
    compute_type = args.compute_type or compute_type
    model = load_model(args.model, device, compute_type)
    model_info = {"engine": "faster-whisper", "model": args.model,
                  "device": device, "compute_type": compute_type}

    # Self-test: run one real decode (VAD off) so a broken CUDA/cuDNN setup is
    # caught now, instead of marking every video as failed.
    try:
        import numpy as np
        test_audio = (np.random.default_rng(0).standard_normal(SAMPLE_RATE * 2) * 0.01).astype(np.float32)
        segs, _ = model.transcribe(test_audio, language=LANGUAGE, vad_filter=False, word_timestamps=True)
        list(segs)
        print("Self-test OK")
    except Exception as e:
        print(f"\nSELF-TEST FAILED on {device}: {type(e).__name__}: {e}")
        print("The speech model cannot run in this environment; nothing was processed.")
        return 2

    ok = err = 0
    run_start = time.time()
    try:
        for i, video in enumerate(pending, 1):
            vid = video_id_of(video)
            print(f"\n[{i}/{len(pending)}] {vid}")
            try:
                entry = transcribe_video(model, video, model_info, args)
            except KeyboardInterrupt:
                raise
            except Exception as e:  # bad/corrupt file, no audio track, ...
                if is_environment_error(e):
                    print(f"   ENVIRONMENT ERROR: {type(e).__name__}: {e}")
                    print("   Stopping the run (this is not the video's fault; it is not marked failed).")
                    break
                err += 1
                print(f"   FAILED: {type(e).__name__}: {e}")
                info = {"error": f"{type(e).__name__}: {e}",
                        "traceback": traceback.format_exc(limit=3),
                        "at": now_iso()}
                update_main(lambda m: m["failed"].__setitem__(vid, info))
                continue

            # 1) save the folder's annotation file (atomic)
            ann_path = annotation_file_for(video)
            with annotations_lock():
                folder_data = load_folder_annotations(ann_path, video)
                upsert_video_entry(folder_data, entry)
                folder_data["updated_at"] = now_iso()
                atomic_write_json(ann_path, folder_data)
                del folder_data

            # 2) only then mark it done in main.json (atomic, re-read from disk)
            def mark_done(m, vid=vid):
                if vid not in m["audio_annotated"]:
                    m["audio_annotated"].append(vid)
                m["failed"].pop(vid, None)
            update_main(mark_done)

            ok += 1
            s = entry["stats"]
            print(f"   {entry['duration_sec']:.1f}s audio -> {s['word_count']} words "
                  f"({s['low_confidence_word_count']} low-conf) in {s['processing_time_sec']:.1f}s")
            print(f"   saved -> {ann_path.relative_to(ANNOTATIONS_DIR.parent)}")
            if entry["full_text"]:
                preview = entry["full_text"][:120]
                print(f"   \"{preview}{'...' if len(entry['full_text']) > 120 else ''}\"")

            del entry
            gc.collect()
    except KeyboardInterrupt:
        print("\nStopped by user. Everything finished so far is saved; run again to continue.")

    mins = (time.time() - run_start) / 60
    print(f"\nDone this run: {ok} annotated, {err} failed, {mins:.1f} min.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
