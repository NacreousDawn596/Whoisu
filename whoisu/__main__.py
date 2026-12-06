"""Command-line entry point."""
from __future__ import annotations

import argparse
import sys

from .processor import process_image, process_stream


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whoisu",
        description="Aesthetic object and scene analysis for images and video.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(command_parser: argparse.ArgumentParser) -> None:
        command_parser.add_argument(
            "--backend", choices=("shapes", "yolo", "yolo-world", "grounding-dino"),
            default="shapes",
            help="Geometric contours, fixed COCO classes, or open-vocabulary prompts.",
        )
        command_parser.add_argument(
            "--model",
            help="YOLO ONNX path, YOLO-World checkpoint, or Grounding DINO model ID.",
        )
        command_parser.add_argument(
            "--prompts-file",
            help="Text file with one open-vocabulary object prompt per line.",
        )
        command_parser.add_argument("--confidence", type=float, default=0.18,
                                    help="YOLO / YOLO-World confidence or Grounding DINO box threshold.")
        command_parser.add_argument("--text-threshold", type=float, default=0.20,
                                    help="Grounding DINO text threshold.")
        command_parser.add_argument("--min-area", type=float, default=180.0,
                                    help="Minimum contour area (shapes backend only).")
        command_parser.add_argument("--max-detections", type=int, default=120)
        command_parser.add_argument(
            "--prompt-batch-size", type=int, default=64,
            help="Maximum open-vocabulary phrases per model pass.",
        )
        command_parser.add_argument(
            "--scan-profile", choices=("fast", "balanced", "deep"),
            default="fast",
            help="Fast samples the vocabulary; balanced broadens it; deep scans every prompt.",
        )
        command_parser.add_argument("--similarity", type=float, default=0.22,
                                    help="Maximum box aspect-ratio distance for similarity links; lower is stricter.")
        command_parser.add_argument("--no-links", action="store_true")
        command_parser.add_argument(
            "--timings", action="store_true",
            help="Print model setup, detection, rendering, and total timings.",
        )

    image = subparsers.add_parser("image", help="Analyze one image.")
    image.add_argument("input", help="Input image path.")
    image.add_argument("-o", "--output", default="whoisu-output.png")
    image.add_argument("--preview", action="store_true")
    add_common(image)

    video = subparsers.add_parser("video", help="Analyze a video file.")
    video.add_argument("input", help="Input video path.")
    video.add_argument("-o", "--output", default="whoisu-output.mp4")
    video.add_argument("--preview", action="store_true",
                       help="Show processed frames in a window.")
    video.add_argument("--detect-every", type=int, default=3,
                       help="Run the full detector every N frames; optical flow tracks between scans.")
    add_common(video)

    camera = subparsers.add_parser("camera", help="Analyze a webcam / camera stream.")
    camera.add_argument("device", nargs="?", type=int, default=0)
    camera.add_argument("-o", "--output", default=None,
                        help="Optional path for recording the annotated stream.")
    camera.add_argument("--no-preview", action="store_true")
    camera.add_argument("--detect-every", type=int, default=3,
                        help="Run the full detector every N frames; optical flow tracks between scans.")
    add_common(camera)

    return parser


def _processing_options(args: argparse.Namespace) -> dict:
    return {
        "min_area": args.min_area,
        "max_detections": args.max_detections,
        "prompt_batch_size": args.prompt_batch_size,
        "scan_profile": args.scan_profile,
        "timings": args.timings,
        "similarity_threshold": args.similarity,
        "show_links": not args.no_links,
        "backend": args.backend,
        "model_path": args.model,
        "confidence_threshold": args.confidence,
        "prompt_file": args.prompts_file,
        "text_threshold": args.text_threshold,
    }


def main() -> int:
    args = build_parser().parse_args()
    try:
        options = _processing_options(args)
        if args.command == "image":
            count = process_image(args.input, args.output, **options)
            print(f"WHOISU: detected {count} objects -> {args.output}")
            if args.preview:
                import cv2
                image = cv2.imread(args.output)
                cv2.imshow("WHOISU // VISION", image)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
        else:
            source = args.input if args.command == "video" else args.device
            preview = args.preview if args.command == "video" else not args.no_preview
            count = process_stream(
                source, args.output, preview=preview,
                detect_every=args.detect_every, **options
            )
            print(f"WHOISU: processed {count} frames")
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f"whoisu: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
