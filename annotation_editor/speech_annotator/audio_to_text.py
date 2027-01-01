"""
audio_to_text.py
================
Automatic Nepali speech annotation for the NSL video dataset.

What it does each time it runs:
  1. Walks  nsl_videos_from_internet/  and finds every video that has no JSON in
     nsl_videos_annotations/1_original_transcription/ yet.
  2. For each of them, one at a time:
       - decodes its audio (16 kHz mono) into memory,
       - transcribes it with the SraVaani Nepali-English model (NVIDIA NeMo) and gets
         the start and end time of every word,
       - writes the result into the JSON of that video,
       - frees the audio from RAM, then moves to the next video.

Folder layout
-------------
nsl_videos_from_internet/
    Bloomlibrary_videos/*.mp4
    YT/Basic sign to learn/*.mp4
    ...
nsl_videos_annotations/                      <- same sub-folders, one JSON per video
    1_original_transcription/                what the model heard (made here, never changed)
    2_modified_transcription/                corrected by a person in the review app
    3_final_annotated_signs/                 only the signed words, made in the review app
    failed.json                              videos that could not be transcribed, with the error

Crash safety
------------
Every JSON write goes: write to "<file>.tmp" -> flush + fsync -> keep the old
file (if there is one) as "<file>.bak" -> atomically swap the new file into place
(os.replace). Stopping the script at any moment (Ctrl+C, power cut) never leaves a
half-written JSON; only the video that was in progress is transcribed again.

Usage
-----
    python audio_to_text.py                     # process everything pending
    python audio_to_text.py --limit 5           # only 5 videos this run
    python audio_to_text.py --device cpu        # do not use the GPU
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
import tempfile
import time
import traceback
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

# The three levels of annotation, each in its own folder inside the annotations folder.
# Every level has the same sub-folders as the videos and one JSON per video.
ORIGINAL_DIR = "1_original_transcription"  # what the speech model heard, never changed
MODIFIED_DIR = "2_modified_transcription"  # the corrected transcription (review app)
SIGNS_DIR = "3_final_annotated_signs"      # only the signed words (review app)
FAILED_JSON = "failed.json"                # videos that could not be transcribed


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
    global VIDEOS_DIR, ANNOTATIONS_DIR
    if videos_dir:
        VIDEOS_DIR = _resolve(videos_dir)
    if annotations_dir:
        ANNOTATIONS_DIR = _resolve(annotations_dir)


def make_level_folders() -> None:
    for name in (ORIGINAL_DIR, MODIFIED_DIR, SIGNS_DIR):
        (ANNOTATIONS_DIR / name).mkdir(parents=True, exist_ok=True)


_s = load_settings()
configure(_s.get("videos_dir"), _s.get("annotations_dir"))
del _s

SCHEMA_VERSION = 1
SAMPLE_RATE = 16000  # the model expects 16 kHz mono

# Speech model: Nepali in Devanagari, English words in English letters.
# https://huggingface.co/ailabpvtltd/sravaani-nepali-english-codemix-asr (CC BY-NC 4.0)
MODEL_REPO = "ailabpvtltd/sravaani-nepali-english-codemix-asr"
MODEL_FILE = "sravaani-ne-en-codemix-12ep.nemo"
MODELS_DIR = HERE / "asr_models"
MAX_PIECE_SECONDS = 28.0  # the model takes up to about 30 s at a time
NO_WORD_TIMES = "the model gave the text but no word times"

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".flv", ".3gp"}
# Folders inside nsl_videos_from_internet that are not videos (e.g. extracted audio)
SKIP_DIR_NAMES = {"audio"}
SKIP_FILE_NAMES = {".gitkeep", "desktop.ini", "thumbs.db"}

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


def file_exists(p: Path) -> bool:
    return os.path.isfile(long_path(p))


def atomic_write_json(path: Path, data) -> None:
    """Write new file first, then swap it in. Old file is kept as .bak."""
    os.makedirs(long_path(path.parent), exist_ok=True)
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
            if file_exists(path):
                shutil.copy2(long_path(path), long_path(bak))
            os.replace(long_path(tmp), long_path(path))  # atomic on NTFS / POSIX
            return
        except PermissionError:
            if attempt == 59:
                raise
            time.sleep(0.25)


def load_json(path: Path, default):
    """Load JSON; if the file is broken, fall back to its .bak copy."""
    if not file_exists(path):
        return default
    for candidate in (path, path.with_name(path.name + ".bak")):
        try:
            with open(long_path(candidate), "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            continue
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            print(f"[warn] could not read {candidate.name}: {e}")
    return default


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


def json_names(videos: list[Path]) -> dict[str, str]:
    """{video_id: path of its JSON inside every level folder}. YT/abc.mp4 -> YT/abc.json.
    If two videos in a folder differ only in the extension (abc.mkv, abc.mp4), the
    second one keeps its extension: abc.mp4.json."""
    names, taken = {}, set()
    for video in videos:
        vid = video_id_of(video)
        has_ext = video.suffix.lower() in VIDEO_EXTS
        name = (vid[: -len(video.suffix)] if has_ext else vid) + ".json"
        if name.lower() in taken:
            name = vid + ".json"
        names[vid] = name
        taken.add(name.lower())
    return names


# --------------------------------------------------------------------------- #
# Transcription
# --------------------------------------------------------------------------- #
def pick_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def get_model_file() -> Path:
    """The model file in asr_models/. Downloaded from Hugging Face the first time (~1.8 GB)."""
    local = MODELS_DIR / MODEL_FILE
    if not local.exists():
        from huggingface_hub import hf_hub_download

        print(f"Downloading {MODEL_FILE} (~1.8 GB) from {MODEL_REPO} ...")
        hf_hub_download(MODEL_REPO, MODEL_FILE, local_dir=str(MODELS_DIR))
    return local


def load_model(device: str):
    import torch
    from nemo.collections.asr.models import ASRModel

    model_file = get_model_file()
    print(f"Loading speech model '{model_file.name}' on {device} ...")
    t = time.time()
    model = ASRModel.restore_from(str(model_file), map_location=torch.device(device)).eval()
    print(f"Model ready in {time.time() - t:.1f}s")
    return model


def audio_offset(container, stream) -> float:
    """Where the sound starts compared to the start of the video file, in seconds."""
    if stream.start_time is None:
        return 0.0
    file_start = container.start_time / 1_000_000 if container.start_time is not None else 0.0
    return round(float(stream.start_time * stream.time_base) - file_start, 3)


def decode_audio(video: Path):
    """Decode the video's audio track to a 16 kHz mono float32 numpy array.
    Returns (audio, audio offset). A video without an audio track gives empty audio."""
    import av
    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    chunks, offset = [], 0.0
    # Open through a file handle so very long (Unicode) Windows paths work.
    with open(long_path(video), "rb") as f, av.open(f, mode="r") as container:
        if container.streams.audio:
            stream = container.streams.audio[0]
            offset = audio_offset(container, stream)
            for frame in container.decode(stream):
                frame.pts = None
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1))
            for out in resampler.resample(None):  # flush
                chunks.append(out.to_ndarray().reshape(-1))
        elif not container.streams.video:
            raise ValueError("not a video file")
    del resampler
    if not chunks:
        return np.zeros(0, dtype=np.float32), offset
    audio = np.concatenate(chunks).astype(np.float32) / 32768.0
    del chunks
    return audio, offset


def r3(x) -> float:
    return round(float(x), 3)


def split_audio(audio, max_seconds: float = MAX_PIECE_SECONDS) -> list:
    """Cut audio longer than max_seconds at its quietest moments.
    Returns [(start second, piece), ...]."""
    import numpy as np

    limit = int(max_seconds * SAMPLE_RATE)
    frame = int(0.05 * SAMPLE_RATE)
    pieces, start = [], 0
    while len(audio) - start > limit:
        lo = start + max(SAMPLE_RATE, limit - 8 * SAMPLE_RATE)
        n = (start + limit - lo) // frame
        energy = (audio[lo:lo + n * frame].reshape(n, frame) ** 2).mean(axis=1)
        energy = np.convolve(energy, np.ones(6) / 6, mode="valid")  # 0.3 s windows
        cut = lo + (int(np.argmin(energy)) + 3) * frame
        pieces.append((start / SAMPLE_RATE, audio[start:cut]))
        start = cut
    pieces.append((start / SAMPLE_RATE, audio[start:]))
    return pieces


def run_model(model, pieces: list, batch_size: int) -> list:
    """Transcribe the audio pieces with word times. Returns one result per piece."""
    import soundfile as sf
    import torch

    if not pieces:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        wavs = []
        for k, piece in enumerate(pieces):
            wavs.append(os.path.join(tmp, f"piece_{k:05d}.wav"))
            sf.write(wavs[-1], piece, SAMPLE_RATE)
        with torch.inference_mode():
            out = model.transcribe(wavs, batch_size=batch_size, timestamps=True, verbose=False)
    if isinstance(out, tuple):
        out = out[0]
    results = [r[0] if isinstance(r, list) else r for r in out]
    if len(results) != len(pieces):
        raise RuntimeError(f"the model returned {len(results)} results for {len(pieces)} pieces")
    return results


def result_text(result) -> str:
    return (result if isinstance(result, str) else str(getattr(result, "text", "") or "")).strip()


def result_words(model, result) -> list[tuple[str, float, float]]:
    """[(word, start, end)] in seconds from the start of the piece."""
    if not result_text(result):
        return []
    stamps = getattr(result, "timestamp", None)
    if not (isinstance(stamps, dict) and "word" in stamps):
        raise RuntimeError(NO_WORD_TIMES)
    try:  # length of one model step, used only if the times are given in steps
        step = float(model.cfg.preprocessor.window_stride) * int(model.encoder.subsampling_factor)
    except Exception:
        step = 0.08
    words = []
    for w in stamps["word"]:
        text = str(w.get("word", "")).strip()
        if text:
            start, end = w.get("start"), w.get("end")
            start = w.get("start_offset", 0) * step if start is None else start
            end = w.get("end_offset", 0) * step if end is None else end
            words.append((text, float(start), float(end)))
    return words


def transcribe_video(model, video: Path, model_info: dict, args) -> dict:
    audio, offset = decode_audio(video)
    duration = len(audio) / SAMPLE_RATE

    try:
        t0 = time.time()
        pieces = [(s, p) for s, p in split_audio(audio) if len(p) >= int(0.2 * SAMPLE_RATE)]
        results = run_model(model, [p for _, p in pieces], args.batch_size)

        words, piece_list = [], []
        for (piece_start, piece), result in zip(pieces, results):
            length = len(piece) / SAMPLE_RATE
            for word, start, end in result_words(model, result):
                start = min(max(0.0, start), length)
                end = min(max(end, start), length)
                words.append({"index": len(words), "word": word, "start": r3(piece_start + start),
                              "end": r3(piece_start + end), "piece": len(piece_list)})
            piece_list.append({"start": r3(piece_start), "end": r3(piece_start + length),
                               "text": result_text(result)})
        elapsed = time.time() - t0
    finally:
        # Free the decoded audio right away; it can be hundreds of MB for long videos.
        del audio
        gc.collect()

    # The same fields as testing/modified_audio_to_text/transcribe_audio_m04.ipynb,
    # so results from both can sit in the same folder.
    return {
        "schema_version": SCHEMA_VERSION,
        "audio_file": None,
        "video_id": video_id_of(video),
        "duration_sec": r3(duration),
        "audio_offset_sec": offset,
        "has_speech": bool(words),
        "full_text": " ".join(p["text"] for p in piece_list if p["text"]),
        "words": words,
        "pieces": piece_list,
        "stats": {
            "word_count": len(words),
            "piece_count": len(piece_list),
            "processing_time_sec": r3(elapsed),
        },
        "asr": {
            **model_info,
            "word_times": "start and end of every word, in seconds from the start of the recording",
            "max_piece_seconds": MAX_PIECE_SECONDS,
            "transcribed_at": now_iso(),
        },
    }


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def is_environment_error(e: Exception) -> bool:
    """CUDA / library / out-of-memory problems: stop the run instead of blaming the video."""
    msg = str(e).lower()
    keys = ("cuda", "cudnn", "cublas", "cannot be loaded", "out of memory", NO_WORD_TIMES)
    return isinstance(e, (RuntimeError, OSError, MemoryError)) and any(k in msg for k in keys)


def parse_args():
    p = argparse.ArgumentParser(description="Auto-transcribe NSL videos (Nepali) into JSON annotations.")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--batch-size", type=int, default=None,
                   help="Audio pieces transcribed together (default: 8 on cuda, 1 on cpu).")
    p.add_argument("--limit", type=int, default=0, help="Process at most N videos this run.")
    p.add_argument("--retry-failed", action="store_true", help="Also retry the videos in failed.json.")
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
    make_level_folders()

    all_videos = find_videos()
    names = json_names(all_videos)
    failed_path = ANNOTATIONS_DIR / FAILED_JSON
    failed = load_json(failed_path, {})

    def target_of(video: Path) -> Path:
        return ANNOTATIONS_DIR / ORIGINAL_DIR / names[video_id_of(video)]

    todo = [v for v in all_videos if not file_exists(target_of(v))]
    pending = [v for v in todo if args.retry_failed or video_id_of(v) not in failed]
    done_count, skipped = len(all_videos) - len(todo), len(todo) - len(pending)
    if args.limit > 0:
        pending = pending[: args.limit]

    print(f"Videos found: {len(all_videos)} | already transcribed: {done_count} | "
          f"failed earlier: {skipped} | to process now: {len(pending)}")

    if args.dry_run or not pending:
        for v in pending:
            print("  -", video_id_of(v))
        return 0

    device = pick_device(args.device)
    args.batch_size = args.batch_size or (8 if device == "cuda" else 1)
    model = load_model(device)
    model_info = {"engine": "nemo", "model": MODEL_REPO, "model_file": MODEL_FILE, "device": device}

    # Self-test: transcribe 2 s of quiet noise so a broken setup is caught now,
    # instead of marking every video as failed.
    try:
        import numpy as np
        test_audio = (np.random.default_rng(0).standard_normal(SAMPLE_RATE * 2) * 0.01).astype(np.float32)
        result_words(model, run_model(model, [test_audio], 1)[0])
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
            except Exception as e:  # bad/corrupt file, not a video, ...
                if is_environment_error(e):
                    print(f"   ENVIRONMENT ERROR: {type(e).__name__}: {e}")
                    print("   Stopping the run (this is not the video's fault; it is not marked failed).")
                    break
                err += 1
                print(f"   FAILED: {type(e).__name__}: {e}")
                failed[vid] = {"error": f"{type(e).__name__}: {e}",
                               "traceback": traceback.format_exc(limit=3),
                               "at": now_iso()}
                atomic_write_json(failed_path, failed)
                continue

            target = target_of(video)
            atomic_write_json(target, entry)
            if failed.pop(vid, None):
                atomic_write_json(failed_path, failed)

            ok += 1
            s = entry["stats"]
            print(f"   {entry['duration_sec']:.1f}s audio -> {s['word_count']} words "
                  f"in {s['processing_time_sec']:.1f}s")
            print(f"   saved -> {target.relative_to(ANNOTATIONS_DIR.parent)}")
            if entry["full_text"]:
                preview = entry["full_text"][:120]
                print(f"   \"{preview}{'...' if len(entry['full_text']) > 120 else ''}\"")

            del entry
            gc.collect()
    except KeyboardInterrupt:
        print("\nStopped by user. Everything finished so far is saved; run again to continue.")

    mins = (time.time() - run_start) / 60
    print(f"\nDone this run: {ok} transcribed, {err} failed, {mins:.1f} min.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
