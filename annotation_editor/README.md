# annotation_editor

Two tools that label each spoken word in the NSL videos with its start and end time:

1. **speech_annotator** transcribes the spoken Nepali in every video with word
   timestamps (faster-whisper `large-v3`, language `ne`) and saves the result as JSON
   in `nsl_videos_annotations/`.
2. **The review app** (PyQt5 desktop app) is used to check those transcriptions: fix
   wrong timings, correct misheard words, remove unnecessary words, then approve.

## Folder layout

```
annotation_editor/
├── README.md
├── requirements.txt
├── setup.bat                    # one-time install (Windows)
├── Review App.pyw               # double-click to open the review app
├── review_app.py                # the review app
├── settings.json                # per computer, not in GitHub (created when needed)
├── speech_annotator/
│   ├── audio_to_text.py         # transcribes every video not done yet
│   ├── run_transcriber.bat      # Windows: runs audio_to_text.py, restarts after a crash
│   ├── download_model.sh        # optional: downloads the Whisper model with resume/retry
│   └── whisper_models/          # Whisper model (~3 GB), not in GitHub
├── nsl_videos_annotations/      # the annotations, not in GitHub (Google Drive)
└── nsl_videos_from_internet/    # the videos, not in GitHub (Google Drive)
```

| File | What it does |
|---|---|
| `speech_annotator/audio_to_text.py` | Transcribes every video that has not been done yet and saves the annotations. |
| `speech_annotator/run_transcriber.bat` | Windows: double-click to run `audio_to_text.py`; it restarts itself after a crash. |
| `speech_annotator/download_model.sh` | Optional: downloads the Whisper model into `speech_annotator/whisper_models/` with resume/retry. |
| `Review App.pyw` / `review_app.py` | The review app. |

## Setup (once per computer)

1. Install **Python 3.9 or newer** from <https://www.python.org/downloads/> and tick
   **"Add python.exe to PATH"** during installation.
2. Double-click **`setup.bat`** in this folder (or run `pip install -r requirements.txt`
   inside `annotation_editor/`).
3. Get the videos folder (`nsl_videos_from_internet/`) and the annotations folder
   (`nsl_videos_annotations/`) from the shared Google Drive (they are not in GitHub) and
   put both inside `annotation_editor/`. The videos folder can also be anywhere else if
   you tell the programs where it is (see below).

The video folder must keep its layout and file names, because each annotation refers
to its video by the path inside this folder (the `video_id`):

```
nsl_videos_from_internet/
    Bloomlibrary_videos/*.mp4
    Youtube_videos/*.mp4          (its audio/ subfolder is skipped)
    YT/<playlist name>/*.mp4
```

## Transcribe

Windows: double-click **`speech_annotator/run_transcriber.bat`**. It runs in its own
window and writes progress to `speech_annotator/run_log.txt`. Or from a terminal,
inside `speech_annotator/`:

```bash
python audio_to_text.py                                         # everything not done yet
python audio_to_text.py --videos-dir "D:/nsl_videos_from_internet" --save-settings
python audio_to_text.py --dry-run                               # only list what is pending
python audio_to_text.py --model medium                          # faster, less accurate
```

`--save-settings` remembers the folders in `settings.json` in this folder (one per
computer, not in GitHub). The review app uses the same file.

It can be stopped at any time (close the window or press Ctrl+C) and continues where
it stopped the next time: videos already listed in `main.json` are skipped and only
the video that was in progress is redone. The first run downloads the model (~3 GB)
from Hugging Face. On a laptop CPU it is slow (videos with a lot of speech can take
several times their length); an NVIDIA GPU is used automatically when present.

## Review

Double-click **`Review App.pyw`** (no console window), or run `python review_app.py`.

If the videos folder is not at `annotation_editor/nsl_videos_from_internet/`, the app
asks where it is the first time. The choice is remembered in `settings.json` and can be
changed on the first screen.

1. The list shows the videos that are transcribed but not approved yet.
2. Open a video. The sentence the speech model heard is shown at the top and never changes.
3. Fix the words on the timeline:
   * drag a word to move it; drag its edges to change start/end time;
   * double-click a word (or use the **Word** box) to correct the text;
   * **Add word** puts a new word at the red playhead on the *Added* track;
   * **Delete word** removes the selected word.
4. **Save & Next** approves the video and opens the next one. **Save & Exit** saves and
   closes. **Cancel** discards the changes.

Keys: `Space` play/pause, `Delete` delete the selected word, mouse wheel scrolls the
timeline, `Ctrl` + wheel zooms.

Corrections are saved in the `review` part of the video's entry in
`nsl_videos_annotations/<folder>.json`, and the video is added to the `approved` list
in `main.json`.

## Annotation data

```
nsl_videos_annotations/
    main.json                    progress lists
    Bloomlibrary_videos.json     one file per video folder
    YT/<playlist name>.json
```

`main.json` has two lists of `video_id`s:

* `audio_annotated`: videos the speech model has transcribed;
* `approved`: videos a person has checked and approved in the review app.

Each video entry in a folder file contains:

* `full_text`: the original sentence from the speech model;
* `words`: each word with `start`, `end`, `probability` and a `low_confidence` flag;
* `segments`, `stats`, `asr`: model details;
* `review`: the human-corrected version (`corrected_words`, `corrected_full_text`,
  `status: "approved"`, `reviewer`, `reviewed_at`).

The original `words` / `full_text` are never overwritten, only `review` is.

Every save writes a new file first and only then replaces the old one (the previous
version is kept as `.bak`). A crash or Ctrl+C can therefore never leave a half-written
file. Both programs use a lock file, so the review app can be used while the
transcription is running.

## Working as a team

The annotations are shared through Google Drive, not GitHub. To avoid overwriting each
other's work, agree on who reviews which folder (each folder has its own JSON file).
`main.json` is shared by everyone.
