# Nepali Sign Language Animation from Speech

> **Note:** The approach has been updated.

## Product Pipeline
1. **Speech → Text** (e.g., Whisper, fine-tuned on our own cleaned NSL video data)
2. **Text → Sign Gloss** (using our NSL dictionary; later, a direct Audio → Gloss model will replace steps 1 and 2)
3. **Gloss → Landmarks** (landmarks extracted for each sign from NSL videos and our own recordings)
4. **Landmarks → 3D Animation** (rendered in Blender)

## Repository Structure (planned, in working order)
```
major/
├── dictionary/
├── annotation_editor/
├── landmarks_extractor/
├── blender_animation/
├── models/
└── documentation/
```

### What each folder does
1. **dictionary/** – Extract the NSL dictionary from books. Each sign has one primary word, and its synonyms are stored under it as secondary words.
2. **annotation_editor/** – Label each spoken word in the NSL videos with its start and end time using a speech-to-text model, then fix wrong timings, correct misheard words and remove unnecessary words. See [annotation_editor/README.md](annotation_editor/README.md).
3. **landmarks_extractor/** – Extract the landmarks of each sign from the labeled NSL videos and from our own recordings.
4. **blender_animation/** – Blender scripts to render animation from landmarks.
5. **models/** – Train models on our cleaned data: Audio → Text, and Audio → Sign Gloss directly (so we don't need two models).

## Shared Database
The images, videos and extracted data are not stored in GitHub. They will be shared through Google Drive.
```
major/
├── dictionary/
│   ├── collections/              # Photographed dictionary pages, one folder per category
│   ├── extracted_data/           # One JSON per category, made by extractor.py
│   └── final_dictionary/         # Final lists of all the signs, including external sources
└── annotation_editor/
    ├── nsl_videos_from_internet/ # NSL videos from Bloom Library and YouTube
    └── nsl_videos_annotations/   # Word timings of each video, made by speech_annotator and the review app
```

## Installation (Python 3.12)
Libraries shared by most parts of the project:
```
pip install -r requirements.txt
```
Each folder has its own `requirements.txt` that installs the shared libraries plus the ones only that folder needs, for example:
```
pip install -r dictionary/requirements.txt
```
The dictionary extractor also needs the [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) program with Nepali language data, installed separately.

## Dictionary
1. Put the photographed pages of each category in its own folder inside `dictionary/collections/`.
2. Run `python dictionary/extractor.py`: it reads each folder's pages, shows the result for review, and saves one JSON per category in `dictionary/extracted_data/`.
3. Run `python dictionary/merger.py`: it adds new signs from `extracted_data/` to `dictionary/final_dictionary/`, skipping signs that are already there.

`final_dictionary/` contains the final lists of all the signs. All external sources shall add content to `uncategorized_signs.json` of `final_dictionary/`, which will be categorized manually.
