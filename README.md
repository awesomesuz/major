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
├── speech_annotator/
├── annotation_editor/
├── sign_grouping/
├── missing_signs/
├── blender_animation/
├── models/
└── documentation/
```

### What each folder does
1. **dictionary/** – Extract the NSL dictionary from books. Each sign has one primary word, and its synonyms are stored under it as secondary words.
2. **speech_annotator/** – Run a speech-to-text model on NSL videos to label each spoken word with its start and end time.
3. **annotation_editor/** – Fix wrong timings, correct misheard words, and remove unnecessary words.
4. **sign_grouping/** – Group similar signs from the labeled data, add new words to the dictionary, and extract landmarks for each word.
5. **missing_signs/** – Find signs missing from the dictionary, shoot them with the Deaf association, and extract their landmarks.
6. **blender_animation/** – Blender scripts to render animation from landmarks.
7. **models/** – Train models on our cleaned data: Audio → Text, and Audio → Sign Gloss directly (so we don't need two models).

## Dataset
The dataset (videos, audio, landmarks, trained models) is not stored in GitHub. It will be shared through Google Drive.

## Installation (Python 3.12)
Requirements will be added as each part is developed.
