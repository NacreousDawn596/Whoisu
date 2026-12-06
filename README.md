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

## 3. Fast open-vocabulary detection (YOLO-World)

**Recommended for everyday scans, especially on CPU.** YOLO-World accepts custom text classes and encodes the selected vocabulary once when the detector is initialized. It then uses a single object-detector pass per image instead of running Grounding DINO once for each prompt batch. Ultralytics documents this as a prompt-then-detect workflow with cached/offline vocabulary embeddings.

Install on NixOS:

```bash
nix develop .#yolo-world

# Keep Nix-provided Python, PyTorch, torchvision and OpenCV visible.
python -m venv --system-site-packages .venv-yolo-world
source .venv-yolo-world/bin/activate
pip install -r requirements-yolo-world.txt
```

Run your existing curiosity list:

```bash
python -m whoisu image input.jpg -o fast-scan.png \
  --backend yolo-world \
  --prompts-file prompts/curiosity.txt \
  --scan-profile fast \
  --timings \
  --preview
```

The default checkpoint is `yolov8s-worldv2.pt`; Ultralytics downloads and caches it on the first run. Select a different checkpoint with `--model`. YOLO-World supports text prompts, but it is not identical to Grounding DINO: detections and recall on small, unusual, or subtle objects may differ. Use Grounding DINO when the fastest path misses something important.

YOLO-World is distributed through Ultralytics. Review the applicable Ultralytics software and model licensing terms before redistributing or using it commercially. WHOISU does not bundle the checkpoint.

## 4. Detailed open-vocabulary detection (Grounding DINO)

This mode accepts text prompts and can look for advertising panels, displays, signs, doors, windows, public infrastructure, architectural details, street clutter, and unusual objects beyond the fixed COCO label set.

The people search is separate from the main vocabulary scan. It uses a lower box/text threshold and two overlapping crops of the lower frame to make small, distant pedestrians easier to see. This improves recall but cannot guarantee that every person will be found, especially when people are tiny, hidden behind others, or poorly lit.

### Speed profiles

Large vocabulary files are useful for discovery, but they are expensive to run exhaustively. WHOISU now supports three scan profiles:

- `fast` (default for Grounding DINO): sample 36 phrases evenly across the vocabulary plus core scene terms. It uses a smaller 512-pixel shortest-edge input and skips the separate pedestrian crop passes.
- `balanced`: sample 128 phrases plus core scene terms, at a 640-pixel shortest edge, with dedicated pedestrian crops.
- `deep`: scan every phrase at the original 800-pixel shortest edge, with the dedicated pedestrian crops and a full-frame people pass.

Balanced and deep profiles use two enlarged lower-frame pedestrian crops. Fast mode puts person/pedestrian prompts directly into its main pass to avoid two extra model forwards.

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

More prompts mean more model passes. Use YOLO-World for the speed-oriented workflow, Grounding DINO fast for a lighter version of the existing pipeline, and Grounding DINO deep for deliberate exhaustive still-image scans. More prompt batches and larger input sizes increase Grounding DINO runtime.

## Observer commentary and computer-vision HUD

WHOISU uses a deliberately visible machine-vision treatment rather than a barely-there annotation layer:

- A calibration grid, perimeter ticks, and viewfinder corners establish the live-scanner feel.
- Family-coloured detection frames use a visible perimeter, strong targeting corners, and centre reticles.
- Up to 42 object tags can show object ID, normalized class name, and confidence, with collision-aware placement and leader lines.
- Same-family similarity links use brighter coloured cores, a soft glow, endpoint reticles, and midpoint nodes.
- The upper-left live-analysis panel reports objects, people, classes, links, high-confidence detections, and scan profile.
- The upper-right class-distribution panel shows category counts and proportional bars.
- The lower-right observer panel contains short natural-language field notes.
- A bottom system-status strip and right-edge confidence/coverage meter complete the instrument-panel appearance.

The source photograph remains visible beneath the overlay. The design is intentionally more pronounced than the earlier pastel HUD; it should read as a computer-vision scanner at a glance, without filling every object with a solid opaque rectangle.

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

- `--backend shapes|yolo|yolo-world|grounding-dino`: select the detector.
- `--model`: YOLO ONNX file or local/Hugging Face Grounding DINO model ID.
- `--prompts-file`: text file of open-vocabulary prompts, one per line.
- `--confidence`: YOLO / YOLO-World confidence or Grounding DINO box threshold (default 0.18).
- `--text-threshold`: Grounding DINO text threshold (default 0.20).
- `--prompt-batch-size`: maximum phrases per caption batch; tokenizer budget is also enforced (default 64).
- `--scan-profile fast|balanced|deep`: choose a representative small, medium, or full vocabulary scan. YOLO-World encodes its selected vocabulary once; Grounding DINO runs one or more prompt batches.
- `--detect-every`: video/camera only; run the full model every N frames (default 3). Intermediate boxes are moved using optical flow.
- `--max-detections`: maximum detections returned per frame (default 120).
- `--timings`: print image/model setup, detection, HUD rendering, file-write, and total times; video also reports average FPS and detector-call counts.
- `WHOISU_TORCH_THREADS`: override the conservative CPU PyTorch thread count (for example, `WHOISU_TORCH_THREADS=4`).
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
