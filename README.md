# WHOISU

> A small computer-vision playground for annotated images and video streams.

WHOISU keeps the original frame visible and layers a minimal red surveillance-style HUD on top: object IDs, contour bounds, shape labels, and links between similar silhouettes.

## What it does

- Analyze a still image or process a video file / webcam stream frame by frame.
- Find contour-based shapes with OpenCV (no neural-network weights or model downloads).
- Label each detection (`OBJECT-001`, …), estimate its geometric family, and draw a fine red callout.
- Connect sufficiently similar contours and show a similarity percentage.
- Preserve the source image; the overlay is drawn on a copy.
- In video mode, associate detections between consecutive frames so IDs remain reasonably stable.

This is classical contour analysis, not semantic object recognition. It works best with reasonably clear, high-contrast shapes. Busy scenes, shadows, overlapping objects, and textured backgrounds can produce false detections.

## Quick start

### NixOS (recommended)

With flakes enabled:

```bash
nix develop
python -m whoisu image path/to/image.jpg -o output.png --preview
```

The development shell provides Python, OpenCV, NumPy, and FFmpeg. If your system uses a non-flake Nix setup, see the fallback below.

### Other Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m whoisu image path/to/image.jpg -o output.png
```

## Usage

Still image:

```bash
python -m whoisu image input.jpg -o output.png --preview
```

Video file (writes an annotated video):

```bash
python -m whoisu video input.mp4 -o output.mp4
```

Webcam (press `q` in the preview window to stop):

```bash
python -m whoisu camera 0 --output output.mp4
```

Useful options:

- `--min-area 180`: ignore tiny contours.
- `--similarity 0.22`: maximum Hu-moment shape distance for a similarity link (lower is stricter).
- `--max-detections 80`: cap detections per frame.
- `--no-links`: hide similarity connections.
- `--no-preview`: process without opening a window (default for video files).

Run `python -m whoisu --help` or `python -m whoisu image --help` for the full CLI.

## How it works

1. Canny edges + morphological closing produce candidate external contours.
2. Geometric filtering removes tiny and degenerate contours.
3. Polygon approximation, circularity, and solidity provide a lightweight shape-family guess.
4. Hu moments / `cv2.matchShapes` compare contour silhouettes.
5. The renderer draws boxes, leader callouts, IDs, family tags, and similarity links.
6. Video mode uses centroid association between adjacent frames to retain IDs where possible.

## Notes

- Video processing is sequential and does not require loading the entire video into memory.
- Webcam support depends on the camera backend and permissions available to OpenCV.
- On Linux/NixOS, if a camera is unavailable, check device permissions (usually `/dev/video*`) and the selected OpenCV/FFmpeg backend.
- Output video uses an MP4V codec. If your player does not support it, transcode with FFmpeg.

## License

MIT
