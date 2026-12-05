# WHOISU

> A computer-vision playground for annotated images and video streams, styled like a minimal red surveillance HUD.

WHOISU supports two different detection approaches. Pick the one that matches the input:

## Detection backends

### 1. Geometric shapes (no model required)

Use this for clean, high-contrast drawings containing circles, rectangles, stars, and other silhouettes.

```bash
python -m whoisu image shapes.png -o annotated.png --backend shapes --preview
```

This uses Canny edges, contour geometry, Hu moments, and `cv2.matchShapes`. It does **not** understand real-world object categories. It is not suitable for busy street photographs.

### 2. Real-world objects (YOLOv8 ONNX)

Use this for photographs and videos containing people, cars, buses, bicycles, and other COCO classes. The runtime uses OpenCV DNN; PyTorch is not required to run WHOISU.

Export a YOLOv8n COCO model to ONNX once (the exported model is not committed to this repository):

```bash
python -m venv .export-env
source .export-env/bin/activate
pip install -r requirements-export.txt
yolo export model=yolov8n.pt format=onnx imgsz=640
```

Then run WHOISU with the exported `yolov8n.onnx`:

```bash
python -m whoisu image street.jpg -o street-hud.png --backend yolo --model yolov8n.onnx --preview
```

For video:

```bash
python -m whoisu video street.mp4 -o street-hud.mp4 --backend yolo --model yolov8n.onnx
```

For a webcam:

```bash
python -m whoisu camera 0 --backend yolo --model yolov8n.onnx
```

The ONNX model is a separate download/export because model weights are large and have their own licensing terms. Check the model licence and usage terms before distributing exported weights or using them commercially.

**Similarity links in YOLO mode** connect detections from the same COCO class whose bounding-box proportions are similar. They are category/shape cues, not proof that two objects are identical. Geometric mode compares the actual contour silhouettes.

## NixOS

The flake provides Python, NumPy, OpenCV, and FFmpeg:

```bash
nix develop
python -m whoisu --help
```

The YOLO ONNX inference backend runs through OpenCV DNN inside this shell. Model export is a one-time setup step and can be performed in a separate Python virtual environment as shown above.

For a system Python environment outside Nix:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Controls

Common options:

- `--backend shapes|yolo`: select the detector.
- `--model path/to/model.onnx`: required by YOLO mode.
- `--confidence 0.25`: YOLO confidence threshold.
- `--similarity 0.22`: maximum Hu-moment distance for a similarity link (lower is stricter).
- `--max-detections 80`: cap detections per frame.
- `--no-links`: hide similarity connections.

Shape-only option:

- `--min-area 180`: ignore small contour regions.

Image preview is opt-in with `--preview`. Video-file preview is also opt-in; press `q` to stop. Webcam preview is on by default; use `--no-preview` to disable it.

## How it works

- Geometric mode rejects border-touching and oversized contours and avoids aggressive morphological closing that can merge unrelated edges.
- YOLO mode letterboxes each frame to 640×640, runs the exported ONNX network via OpenCV DNN, and applies class-aware non-maximum suppression.
- Similarity matching is only performed within the same family/class.
- Video mode tracks detections between adjacent frames using centroid distance and class consistency.
- All annotations are drawn on a copy of the source frame.

## Limitations

Geometric contours work best on isolated, high-contrast silhouettes. A crowded photograph needs a trained detector to distinguish objects from textures. YOLOv8n COCO detects its trained categories only; it will not reliably identify every sign, window, logo, or arbitrary shape. Detection quality depends on image resolution, occlusion, lighting, and the model's training data.

Video is processed sequentially, one frame at a time. Output video uses MP4V; transcode with FFmpeg if your player does not support it.

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT for the WHOISU source code. Third-party model weights remain under their own licences.
