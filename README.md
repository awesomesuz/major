# Nepali Sign Language Animation from Speech

## Product Pipeline
1. **Speech → Text** (e.g, Whisper; and We might follow the path of our fellow team's minor project by optimizing that model for this part)  
2. **Text → Sign Language Tokens** (rule‑based, or neural translation, or maybe hybrid; we will decide later)  
3. **Tokens → State Vectors** (trained model that outputs vectors for head, arms, and hands)  
4. **State Vectors → 3D Animation** (vector translation, 2D projection and display, then interpolation for animation)

## Repository Structure (in working order)
major/
├── dataset/ # Not stored in GitHub (only samples will be shared in github, and full dataset in google drive)
├── annotation_editor/
├── dataset_cleaner/
├── training/ # Training notebooks & saved models
├── camera_app/
├── animation/ # Animation scripts
└── documentation/


## Installation (Python 3.12)
```bash
python -m pip install opencv-python numpy
# OpenCV is used only for this first commit just as a placeholder, It will be replaced in the later uploads
# For later phases we might need: torch, scipy, pygame, etc.
```