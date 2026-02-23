# YOLO-Based Image Manipulation

A command-line tool that uses YOLO11 segmentation to perform four image manipulation operations: object removal, object replacement, background removal, and background replacement.

---

> **Note:** The YOLO model (`yolo11n-seg.pt`, ~6 MB) is downloaded automatically on first run.

---

## Usage

```
python main.py
```

You will be presented with an interactive menu:

```
┌─────────────────────────────────────────┐
│       YOLO Image Manipulation Tool      │
├─────────────────────────────────────────┤
│  1. Remove object                       │
│  2. Replace object                      │
│  3. Remove background                   │
│  4. Replace background                  │
│  0. Exit                                │
└─────────────────────────────────────────┘
```

---

## Features

### 1. Remove Object
Detects all objects in an image, lets you pick one by class name, and inpaints over it to fill the gap naturally.

**Inputs:** source image  
**Output:** image with the selected object removed

### 2. Replace Object
Replaces a detected object with another image, fitted to the object's bounding box and blended using seamless cloning.

**Inputs:** source image, replacement image, target class name  
**Output:** image with the object replaced

### 3. Remove Background
Segments all foreground objects, removes the background, and outputs a transparent PNG.

**Inputs:** source image  
**Output:** RGBA PNG with transparent background

### 4. Replace Background
Removes the background and composites the foreground onto a new background image.

**Inputs:** source image, new background image  
**Output:** image with the background replaced

---

## Image Compatibility

`cv2.imread` can silently fail on some images with non-standard encoding or metadata. If this happens, re-save the image first using PIL:

```python
from PIL import Image
img = Image.open("your_image.jpg")
img.save("your_image.jpg")
```

---

## Project Structure

```
project/
├── main.py        # Main script
├── inputs/        # Put your input images here
├── README.md
└── yolo11n-seg.pt # Downloaded automatically on first run
```

---

## Notes

- Class names are COCO dataset names (e.g. `person`, `car`, `bird`, `dog`).
- If multiple instances of the same class are detected, you will be prompted to choose which one.
- Output files are saved in the working directory by default, but a custom path can be entered at the prompt.

## Requirements

- Python 3.9+
- ultralytics
- opencv-python 4.10+
- numpy 2.0.0
- Pillow