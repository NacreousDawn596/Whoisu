# WHOISU

> A computer-vision playground that scans images and video, then leaves little observer notes over a minimal scene HUD.

WHOISU has three detection backends:

## 1. Geometric shapes

For clean, high-contrast drawings containing circles, rectangles, stars, and other silhouettes.

```bash
python -m whoisu image shapes.png -o annotated.png --backend shapes --preview
```

Uses OpenCV contours, geometric descriptors, and Hu-moment similarity. It does not understand real-world object categories and is not suitable for busy street photographs.

## 2. Fixed real-world classes (YOLOv8 ONNX)

For people, cars, buses, bicycles, and the 80 COCO categories. Inference runs through OpenCV DNN; PyTorch is not required at runtime.

Export a YOLOv8n COCO model to ONNX in a separate environment:

```bash
python -m venv .export-env
source .export-env/bin/activate
pip install -r requirements-export.txt
yolo export model=yolov8n.pt format=onnx imgsz=640
```

Then:

```bash
python -m whoisu image street.jpg -o street-hud.png \
  --backend yolo --model yolov8n.onnx --preview
```

This is a fixed-vocabulary detector. It cannot be prompted to discover arbitrary panel types or unusual objects.

## 3. Open-vocabulary scene observer (Grounding DINO)

This mode accepts text prompts and can look for advertising panels, displays, signs, doors, windows, public infrastructure, architectural details, street clutter, and unusual objects beyond the fixed COCO label set.

The people search is separate from the main vocabulary scan. It uses a lower box/text threshold and two overlapping crops of the lower frame to make small, distant pedestrians easier to see. This improves recall but cannot guarantee that every person will be found, especially when people are tiny, hidden behind others, or poorly lit.

### Speed profiles

Large vocabulary files are useful for discovery, but they are expensive to run exhaustively. WHOISU now supports three scan profiles:

- `fast` (default): sample 72 phrases evenly across the entire vocabulary, so every section still contributes.
- `balanced`: sample 192 phrases.
- `deep`: scan every phrase in the file.

The dedicated people pass still runs separately. Fast and balanced profiles skip the extra full-frame people pass and use two enlarged lower-frame crops.

```bash
# Fast everyday scan
python -m whoisu image street.jpg -o fast.png \
  --backend grounding-dino --prompts-file prompts/urban-scene.txt \
  --scan-profile fast

# Wider vocabulary coverage
python -m whoisu image street.jpg -o balanced.png \
  --backend grounding-dino --prompts-file prompts/urban-scene.txt \
  --scan-profile balanced

# Full vocabulary sweep (slowest)
python -m whoisu image street.jpg -o deep.png \
  --backend grounding-dino --prompts-file prompts/curiosity.txt \
  --scan-profile deep
```

### NixOS

```bash
nix develop .#open-vocabulary
python -m whoisu image street.jpg -o street-scan.png \
  --backend grounding-dino \
  --prompts-file prompts/urban-scene.txt \
  --preview
```

On a regular Python environment:

```bash
python -m venv .venv-open-vocabulary
source .venv-open-vocabulary/bin/activate
pip install -r requirements.txt
pip install -r requirements-open-vocabulary.txt
```

The first run downloads and caches the default `IDEA-Research/grounding-dino-tiny` model from Hugging Face. CPU, CUDA, and Apple MPS are selected automatically when available. The default Nix shell uses CPU PyTorch.

### Large prompt libraries

WHOISU now ships with two large prompt libraries:

- `prompts/urban-scene.txt`: people-related accessories and actions, vehicles, road infrastructure, buildings, panels, advertising, signage, cameras, electronics, street furniture, retail, construction, small objects, nature, art, and architectural details.
- `prompts/curiosity.txt`: utility hardware, overlooked street fixtures, obscure architectural features, small mechanical/electrical parts, and unusual objects.

Each file contains hundreds of phrases. The person vocabulary is additionally run in a dedicated high-recall pass. Long vocabularies are split using both a phrase-count limit and the tokenizer's text-token budget, so later entries are not silently chopped off by a single oversized caption.

Example:

```bash
python -m whoisu image input.jpg -o scan.png \
  --backend grounding-dino \
  --prompts-file prompts/curiosity.txt \
  --confidence 0.25 \
  --text-threshold 0.20 \
  --prompt-batch-size 64 \
  --preview
```

You can add your own terms. Make a text file with one description per line and pass it through `--prompts-file`.

```text
small wall-mounted control box
a strange metal object attached to a pole
a digital menu screen
a tiny camera under an awning
a decorative object on a rooftop
```

### Performance note

More prompts mean more model passes. Use `fast` for most work and `deep` for a deliberate still-image sweep. The curiosity vocabulary is especially expensive when scanned exhaustively.

## Observer commentary and HUD

The scene HUD uses a richer, layered layout while keeping the source image dominant:

- A top-left identity/status module with object, people, family, connection, and scan-profile readouts.
- A top-right family registry showing the most common detected categories and relative counts.
- Thin family-coloured object frames, brighter corner brackets, and small category-aware ID callouts.
- A bottom-right observer-notes panel with short natural-language observations.
- A compact footer with scan mode, detection count, and similarity-link count.
- Subtle viewfinder corners and calibration ticks around the frame.
- Similarity links use family colours and connect nearby objects of the same category. Each object can take part in up to two links, with a total on-screen cap to keep connections readable.
- People remain summarized as a crowd rather than linked into visual spaghetti.

The renderer shows up to 90 detection frames and uses collision-aware placement for up to 34 object callouts. The family registry and observer notes are separate panels so the HUD feels populated without turning every detection into a large text box.

The notes use small deterministic templates based on the detected category, count, and simple bounding-box geometry. Examples include:

- "what's this camera watching?"
- "pole. long hehe."
- "another ad fighting for attention."
- "people everywhere. this place is busy."
- "wonder what's happening behind that glass."

These are playful observer-style captions, not thoughts generated by the detector or claims about what an object is doing. Unknown labels receive a general curiosity note.

## Video and webcam

Video file:

```bash
python -m whoisu video street.mp4 -o street-scan.mp4 \
  --backend grounding-dino \
  --prompts-file prompts/urban-scene.txt
```

Webcam:

```bash
python -m whoisu camera 0 \
  --backend grounding-dino \
  --prompts-file prompts/urban-scene.txt
```

Video is processed sequentially, one frame at a time. By default the semantic detector runs every three frames; Lucas–Kanade optical flow propagates existing boxes across the two in-between frames, and the tracker keeps IDs stable. Set `--detect-every 1` for a full detector pass on every frame, or increase the interval for more speed (with less frequent correction). Press `q` to stop a preview.

## CLI options

- `--backend shapes|yolo|grounding-dino`: select the detector.
- `--model`: YOLO ONNX file or local/Hugging Face Grounding DINO model ID.
- `--prompts-file`: text file of open-vocabulary prompts, one per line.
- `--confidence`: YOLO confidence or Grounding DINO box threshold (default 0.25).
- `--text-threshold`: Grounding DINO text threshold (default 0.20).
- `--prompt-batch-size`: maximum phrases per caption batch; tokenizer budget is also enforced (default 64).
- `--scan-profile fast|balanced|deep`: select 72, 192, or all prompt phrases.
- `--detect-every`: video/camera only; run the full model every N frames (default 3). Intermediate boxes are moved using optical flow.
- `--max-detections`: maximum detections returned per frame (default 120).
- `--similarity`: maximum log-aspect-ratio distance for similarity links; lower is stricter.
- `--no-links`: hide similarity connections.
- `--min-area`: minimum contour area for geometric mode.

Image/video preview is opt-in with `--preview`. Webcam preview is on by default; use `--no-preview` to disable it.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Licensing

WHOISU source code is MIT. Grounding DINO tiny is listed as Apache-2.0 on its Hugging Face model card. The separate Ultralytics YOLO backend has its own model/software licensing requirements. Model weights are not committed to this repository.
