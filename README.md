# Nepali Sign Language Animation from Speech

> **Note:** The approach has been updated.

## Product Pipeline
1. **Speech → Text** (SraVaani Nepali-English model, later fine-tuned on our own cleaned NSL video data)
2. **Text → Sign Gloss** (using our NSL dictionary; later, a direct Audio → Gloss model will replace steps 1 and 2)
3. **Gloss → Landmarks** (landmarks extracted for each sign from NSL videos and our own recordings)
4. **Landmarks → 3D Animation** (rendered in Blender)

## Repository Structure (planned, in working order)
```
major/
├── dictionary/
├── annotation_editor/
├── sign_extraction/
├── blender_animation/
├── models/
└── documentation/
```

### What each folder does
1. **dictionary/** – Extract the NSL dictionary from books. Each sign has one primary word, and its synonyms are stored under it as secondary words.
2. **annotation_editor/** – Label the signs in the NSL videos with their start and end time, in three steps that are each kept: the original transcription from a speech-to-text model, the modified (corrected) transcription, and the final annotated signs. See [annotation_editor/README.md](annotation_editor/README.md).
3. **sign_extraction/** – Extract the landmarks of each sign from the labeled NSL videos and from our own recordings.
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
├── annotation_editor/
│   ├── nsl_videos_from_internet/ # NSL videos from Bloom Library and YouTube
│   └── nsl_videos_annotations/   # One JSON per video: original transcription, modified transcription, final annotated signs
└── sign_extraction/
    └── extracted_data/           # Landmark JSON of each sign, with its recorded video
```

## Installation (Python 3.12.x)
Use Python 3.12.x, for example [3.12.10](https://www.python.org/downloads/release/python-31210/). Newer versions such as 3.13 do not work.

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
4. Run `python dictionary/modify_dictionary.py` to complete the final dictionary:
   - **Assign sign tags:** gives every sign without a tag its own unique one (`sign_id`, like `NSL-0001`). Only one person should do this, so that two signs never get the same tag.
   - **Write meanings:** the English and Nepali meaning of each sign. **Edit words** corrects its words, and **Same sign as** links it to another sign made with the same hand movement (`same_sign_as`).
   - **Move signs:** from one category to another, or to a new category.
   - **Add a sign:** for signs that are not in the dictionary yet.

   The merger does not add a sign again after it was moved or corrected here.

`final_dictionary/` contains the final lists of all the signs. All external sources shall add content to `uncategorized_signs.json` of `final_dictionary/`, which will be categorized manually.

## Sign Extraction
Install its libraries first: `pip install -r sign_extraction/requirements.txt`

- **From a video:** run `python sign_extraction/video_to_json/main.py video.mp4`. It saves the landmarks in `sign_extraction/video_to_json/test_outputs/main_sign.json`. Without a video path, a file dialog opens.
- **From the webcam:** run `python sign_extraction/from_live_camera/test1.py`. It records a 3-second take, asks for the sign name, and saves the video and its JSON in `sign_extraction/extracted_data/from_live_camera/`.
- **View the result:** run `python sign_extraction/viewers/skeleton_3Dview.py sign.json` for a 3D skeleton, or `python sign_extraction/viewers/skeleton_on_video.py sign.json video.mp4` to draw it over the video. `hands_closeup.py` and `bone_lengths.py` in the same folder show the hands and the bone lengths.

`test1_raw_output.py` to `test6_no_legs.py` in `video_to_json/` are the earlier versions that led to `main.py`.
