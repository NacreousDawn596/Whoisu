"""Command-line entry point."""
from __future__ import annotations

import argparse
import sys

from .processor import process_image, process_stream


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whoisu",
        description="Aesthetic contour detection for images and video streams.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(command_parser: argparse.ArgumentParser) -> None:
        command_parser.add_argument("--backend", choices=("shapes", "yolo"),
                                    default="shapes",
                                    help="Geometric contours or semantic YOLO objects.")
        command_parser.add_argument("--model", help="YOLOv8 COCO ONNX model (required for --backend yolo).")
        command_parser.add_argument("--confidence", type=float, default=0.25,
                                    help="YOLO confidence threshold.")
        command_parser.add_argument("--min-area", type=float, default=180.0,
                                    help="Minimum contour area (shapes backend only).")
        command_parser.add_argument("--max-detections", type=int, default=80)
        command_parser.add_argument("--similarity", type=float, default=0.22,
                                    help="Maximum cv2.matchShapes distance; lower is stricter.")
        command_parser.add_argument("--no-links", action="store_true")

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
    add_common(video)

    camera = subparsers.add_parser("camera", help="Analyze a webcam / camera stream.")
    camera.add_argument("device", nargs="?", type=int, default=0)
    camera.add_argument("-o", "--output", default=None,
                        help="Optional path for recording the annotated stream.")
    camera.add_argument("--no-preview", action="store_true")
    add_common(camera)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.command == "image":
            count = process_image(
                args.input, args.output, args.min_area, args.max_detections,
                args.similarity, not args.no_links, args.backend, args.model,
                args.confidence,
            )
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
                source, args.output, args.min_area, args.max_detections,
                args.similarity, not args.no_links, preview, args.backend,
                args.model, args.confidence,
            )
            print(f"WHOISU: processed {count} frames")
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        print(f"whoisu: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
