# WHOISU

> A computer-vision playground for annotated images and video streams, styled like a minimal red surveillance HUD.

WHOISU has three detector backends. They solve different problems:

## Detection backends

### 1. Geometric shapes (no model required)

For clean, high-contrast drawings containing circles, rectangles, stars, and other silhouettes.

```bash
python -m whoisu image shapes.png -o annotated.png --backend shapes --preview
```

Uses Canny edges, contour geometry, Hu moments, and `cv2.matchShapes`. This mode does not understand real-world object categories and is not suitable for busy street photographs.

### 2. Fixed real-world classes (YOLOv8 ONNX)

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

### 3. Open-vocabulary scene scan (Grounding DINO)

This mode accepts text prompts instead of being restricted to the COCO class list. It can look for things such as advertising panels, billboards, digital displays, posters, shop signs, windows, kiosks, control panels, street furniture, unusual fixtures, and objects you add yourself.

Grounding DINO's text-conditioned detector supports open-set categories and referring expressions; the default model is the small `IDEA-Research/grounding-dino-tiny` checkpoint. See the model card and its Apache-2.0 licence before redistributing weights.

On NixOS with flakes:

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

Then run the same command. The first run downloads and caches the model weights from Hugging Face. It can run on CPU; CUDA or Apple MPS is used automatically when available.

Custom prompts: make a text file with one phrase per line and pass it with `--prompts-file`.

```text
advertising panel
digital information screen
electrical cabinet
wall-mounted control panel
menu board
vending machine
security camera
street sculpture
```

For example:

```bash
python -m whoisu image input.jpg -o output.png \
  --backend grounding-dino --prompts-file my-prompts.txt \
  --confidence 0.30 --text-threshold 0.25 --preview
```

The default urban vocabulary lives in `prompts/urban-scene.txt`. A second `prompts/curiosity.txt` vocabulary deliberately adds less common street fixtures and details. Both files are meant to be edited: add obscure, local, or scene-specific things you want WHOISU to pay attention to.

## Occurrence and curiosity annotations

The overlay now groups detections by normalized label:

- A label seen once receives a `UNIQUE` callout.
- Common repeated labels are condensed into group labels such as `PERSON x8 REPEATED`.
- Every detected box keeps a small object ID.
- Similarity lines are reduced to a sparse matching instead of drawing every possible pair.
- Labels are collision-aware and capped so dense scenes stay readable.

The HUD reports the total number of detections, singleton categories, repeated groups, and displayed similarity links. Occurrence counts are computed per image or per video frame, not accumulated across the whole video.

The detector does not have unlimited curiosity: it can only search for concepts described in the prompt vocabulary. Grounding DINO generalizes beyond fixed COCO labels, but it may still miss objects, confuse similar categories, or return false positives. Add specific prompts for unusual items and tune the thresholds for the scene.

## Video and webcam

Video file:

```bash
python -m whoisu video street.mp4 -o street-scan.mp4 \
  --backend grounding-dino --prompts-file prompts/urban-scene.txt
```

Webcam:

```bash
python -m whoisu camera 0 \
  --backend grounding-dino --prompts-file prompts/urban-scene.txt
```

Video is processed sequentially, one frame at a time. IDs are associated between adjacent frames with a class-aware centroid tracker. Press `q` to stop a preview.

## NixOS

- `nix develop`: lightweight shell with Python, NumPy, OpenCV, and FFmpeg.
- `nix develop .#open-vocabulary`: optional shell with PyTorch and Transformers for Grounding DINO.

The open-vocabulary Nix shell uses the nixpkgs CPU PyTorch build. NVIDIA CUDA setups may need a CUDA-enabled PyTorch environment configured for the host driver.

## Controls

- `--backend shapes|yolo|grounding-dino`: select the detector.
- `--model`: ONNX file for YOLO or local/Hugging Face model ID for Grounding DINO. Grounding DINO defaults to `IDEA-Research/grounding-dino-tiny`.
- `--prompts-file`: text file of open-vocabulary prompts, one per line.
- `--confidence`: YOLO confidence or Grounding DINO box threshold (default 0.30).
- `--text-threshold`: Grounding DINO text threshold (default 0.25).
- `--max-detections 60`: cap detections per frame.
- `--similarity 0.22`: maximum Hu-moment distance for similarity links.
- `--no-links`: hide similarity connections.
- `--min-area 180`: minimum contour area for geometric mode.

Image and video preview are opt-in with `--preview`. Webcam preview is on by default; use `--no-preview` to disable it.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Licensing

WHOISU source code is MIT. Grounding DINO tiny is listed as Apache-2.0 on its Hugging Face model card. The YOLO ONNX path uses Ultralytics models and has separate AGPL-3.0 / Enterprise licensing requirements; review those terms before distributing or embedding the model in a product. Model weights are not committed to this repository.
