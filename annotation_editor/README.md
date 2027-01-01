# annotation_editor

Two tools that turn the NSL videos into a list of signs with their start and end time:

1. **speech_annotator** transcribes the spoken Nepali in every video, with the time of
   every word. It uses the
   [SraVaani Nepali-English model](https://huggingface.co/ailabpvtltd/sravaani-nepali-english-codemix-asr)
   (NVIDIA NeMo): Nepali in Devanagari, English words in English letters. Its license
   is CC BY-NC 4.0 (non-commercial use only).
2. **The review app** (PyQt5 desktop app) has two editors: the **Transcription Editor**
   to correct what the model heard, and the **Sign Editor** to keep only the words that
   are signed and move them to where they are signed.

Each step saves to its own folder, so the earlier versions are always kept:

| Folder in `nsl_videos_annotations/` | What is in it | Made by |
|---|---|---|
| `1_original_transcription/` | What the model heard. Never changed. | speech_annotator |
| `2_modified_transcription/` | The corrected transcription, with the time each word is spoken. | Transcription Editor |
| `3_final_annotated_signs/` | Only the signed words, with the time each one is signed. | Sign Editor |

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
│   ├── download_model.sh        # optional: downloads the speech model with resume/retry
│   └── asr_models/              # speech model (~1.8 GB), not in GitHub
├── nsl_videos_annotations/      # the annotations, not in GitHub (Google Drive)
└── nsl_videos_from_internet/    # the videos, not in GitHub (Google Drive)
```

| File | What it does |
|---|---|
| `speech_annotator/audio_to_text.py` | Transcribes every video that has not been done yet and saves the annotations. |
| `speech_annotator/run_transcriber.bat` | Windows: double-click to run `audio_to_text.py`; it restarts itself after a crash. |
| `speech_annotator/download_model.sh` | Optional: downloads the speech model into `speech_annotator/asr_models/` with resume/retry. |
| `Review App.pyw` / `review_app.py` | The review app. |

## Setup (once per computer)

1. Install **Python 3.12.x**, for example [3.12.10](https://www.python.org/downloads/release/python-31210/),
   and tick **"Add python.exe to PATH"** during installation. Newer versions such as 3.13
   do not work.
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
python audio_to_text.py --limit 5                               # only 5 videos this run
```

`--save-settings` remembers the folders in `settings.json` in this folder (one per
computer, not in GitHub). The review app uses the same file.

It can be stopped at any time (close the window or press Ctrl+C) and continues where
it stopped the next time: videos that already have a file in `1_original_transcription/`
are skipped and only the video that was in progress is redone. Videos that could not be
transcribed are listed in `failed.json`; `--retry-failed` tries them again. The first
run downloads the model (~1.8 GB) from Hugging Face into `speech_annotator/asr_models/`.
An NVIDIA GPU is used automatically when the installed PyTorch supports it; without one
it runs on the CPU, which is slower. NeMo is mainly used on Linux, so if it does not
install or run on Windows, use WSL.

Transcripts made somewhere else can be copied into `1_original_transcription/` if they
have the same fields (see below) and the same sub-folders and names as the videos.

## Review

Double-click **`Review App.pyw`** (no console window), or run `python review_app.py`.

If the videos folder is not at `annotation_editor/nsl_videos_from_internet/`, the app
asks where it is the first time. The choice is remembered in `settings.json` and can be
changed above the video list.

1. Choose what to review: **Transcription Editor** or **Sign Editor**. **Change mode**
   above the list goes back to this choice.
2. The list shows every video with its status. The buttons above it show all videos, only
   the ones to do, or only the done ones; the search box also finds folder names.

   | Status | Meaning |
   |---|---|
   | Not started | Ready to review. |
   | In progress | Saved, but not finished. |
   | Done | Finished. It can be opened again to fix something. |
   | Locked | Sign Editor only: review the transcription of this video first. |
   | Text changed, check again | Sign Editor only: the transcription was changed after the signs were done. The signs are kept. |
   | Not transcribed | No file in `1_original_transcription/` yet. It can still be opened to add the words by hand, for example for a video without sound. |

3. Open a video. The text from the step before is shown at the top and can't be edited here.
4. Fix the words on the timeline:
   * drag a word to move it; drag its edges to change start/end time;
   * double-click a word (or use the **Word** box) to correct the text;
   * **Add word** puts a new word at the red playhead on the *Added* track;
   * **Delete word** removes the selected word (in the Sign Editor: every word that is
     not signed).
5. **Done & Next** finishes the video and opens the next one to do. **Done** finishes it and
   goes back to the list. **Save for later** saves it as in progress. **Cancel** discards the
   changes. If nobody speaks in a video, just click **Done**; its signs are added by hand in
   the Sign Editor.

Keys: `Space` play/pause, `Delete` delete the selected word, mouse wheel scrolls the
timeline, `Ctrl` + wheel zooms.

## Annotation data

Every level has the same sub-folders as the videos and one JSON per video:

```
nsl_videos_annotations/
    1_original_transcription/YT/<playlist name>/<video name>.json
    2_modified_transcription/YT/<playlist name>/<video name>.json
    3_final_annotated_signs/YT/<playlist name>/<video name>.json
    failed.json                  videos that could not be transcribed, with the error
```

All times are in seconds. Every file has `video_id`, `full_text` and `words`, where each
word has `word`, `start` and `end`. The other fields are:

* **Level 1:** `audio_offset_sec` is how much later the sound starts than the picture. The
  word times count from the start of the sound; the review app adds the offset when it
  makes the level 2 copy. `pieces`, `stats` and `asr` are model details.
* **Level 2:** `status` (`in_progress` or `done`), `reviewer`, `saved_at` and `changed_at`
  (when the words or their times last changed). `original_index` is the word's index in
  level 1, empty for added words.
* **Level 3:** `status`, `reviewer`, `saved_at`, and `transcription_changed_at`, the version of
  level 2 the signs were checked against. `spoken_start` and `spoken_end` keep the time the
  word was spoken, empty for added words. `sign_id` is empty for now; it is meant for
  linking the sign to the dictionary.

`track` is 0 for words from the level before and 1 for words on the *Added* track.

Every save writes a new file first and only then replaces the old one (the previous
version is kept as `.bak`). A crash or Ctrl+C can therefore never leave a half-written
file. The transcriber only writes level 1 and the review app only levels 2 and 3, so the
app can be used while the transcription is running.

## Working as a team

The annotations are shared through Google Drive, not GitHub. To avoid overwriting each
other's work, agree on who reviews which folder. Two people can work on different videos
at the same time, because each video has its own files.
