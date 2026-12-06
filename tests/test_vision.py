import unittest
from pathlib import Path

import cv2
import numpy as np

from whoisu.commentary import make_observation
from whoisu.detection import Detection, classify_shape, extract_objects
from whoisu.matching import compare_objects
from whoisu.open_vocabulary import (
    DEFAULT_PROMPTS,
    PERSON_PROMPTS,
    load_prompts,
    normalize_label,
)
from whoisu.overlay import render_overlay
from whoisu.yolo import COCO_CLASSES


class VisionTests(unittest.TestCase):
    def test_circle_is_classified(self):
        image = np.zeros((220, 220), dtype=np.uint8)
        cv2.circle(image, (110, 110), 55, 255, -1)
        contours, _ = cv2.findContours(
            image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        self.assertEqual(classify_shape(contours[0]), "CIRCLE")

    def test_similar_circles_are_linked(self):
        frame = np.zeros((320, 520, 3), dtype=np.uint8)
        cv2.circle(frame, (130, 150), 48, (255, 255, 255), 3)
        cv2.circle(frame, (370, 150), 34, (255, 255, 255), 3)
        detections = extract_objects(frame, min_area=100)
        self.assertGreaterEqual(len(detections), 2)
        links = compare_objects(detections, threshold=0.22)
        self.assertTrue(links)

    def test_image_border_is_not_reported_as_an_object(self):
        frame = np.zeros((320, 520, 3), dtype=np.uint8)
        cv2.line(frame, (0, 0), (519, 0), (255, 255, 255), 3)
        cv2.circle(frame, (130, 150), 48, (255, 255, 255), 3)
        cv2.circle(frame, (370, 150), 34, (255, 255, 255), 3)
        detections = extract_objects(frame, min_area=100)
        self.assertGreaterEqual(len(detections), 2)
        self.assertTrue(all(
            detection.bbox[2] < frame.shape[1] * 0.72
            and detection.bbox[3] < frame.shape[0] * 0.72
            for detection in detections
        ))

    def test_similarity_never_crosses_families(self):
        circle = np.zeros((100, 100), dtype=np.uint8)
        rectangle = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(circle, (50, 50), 35, 255, -1)
        cv2.rectangle(rectangle, (15, 25), (85, 75), 255, -1)
        circle_contour = cv2.findContours(
            circle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0][0]
        rectangle_contour = cv2.findContours(
            rectangle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0][0]
        objects = [
            Detection(circle_contour, (15, 15, 70, 70), (50, 50), 1, "CIRCLE"),
            Detection(rectangle_contour, (15, 25, 70, 50), (50, 50), 1, "RECTANGLE"),
            Detection(circle_contour.copy(), (20, 20, 60, 60), (50, 50), 1, "CIRCLE"),
        ]
        links = compare_objects(objects, threshold=0.22)
        self.assertEqual(len(links), 1)
        self.assertEqual((links[0].first, links[0].second), (0, 2))

    def test_overlay_does_not_mutate_source(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.rectangle(frame, (50, 40), (180, 120), (255, 255, 255), 3)
        original = frame.copy()
        detections = extract_objects(frame, min_area=50)
        rendered = render_overlay(frame, detections)
        self.assertTrue(np.array_equal(frame, original))
        self.assertEqual(rendered.shape, frame.shape)

    def test_coco_model_has_expected_classes(self):
        self.assertEqual(len(COCO_CLASSES), 80)
        self.assertIn("PERSON", COCO_CLASSES)
        self.assertIn("CAR", COCO_CLASSES)

    def test_people_have_a_dedicated_prompt_pass(self):
        lowered = {item.lower() for item in PERSON_PROMPTS}
        self.assertIn("person", lowered)
        self.assertIn("pedestrian", lowered)
        self.assertIn("crowd of people", lowered)

    def test_prompt_aliases_normalize_synonyms(self):
        self.assertEqual(normalize_label("SECURITY CAMERA SURVEILLANCE CAMERA"), "CAMERA")
        self.assertEqual(normalize_label("person walking"), "PERSON")
        self.assertEqual(normalize_label("advertising panel"), "BILLBOARD")
        self.assertEqual(normalize_label("wall-mounted panel"), "PANEL")

    def test_default_prompt_list_is_not_empty(self):
        self.assertGreater(len(DEFAULT_PROMPTS), 40)

    def test_urban_prompt_vocabulary_is_large(self):
        prompts = load_prompts(Path("prompts/urban-scene.txt"))
        self.assertGreater(len(prompts), 500)

    def test_curiosity_prompt_vocabulary_is_large(self):
        prompts = load_prompts(Path("prompts/curiosity.txt"))
        self.assertGreater(len(prompts), 250)

    def test_observer_writes_camera_commentary(self):
        contour = np.array([[[0, 0]], [[40, 0]], [[40, 30]], [[0, 30]]], dtype=np.int32)
        detection = Detection(
            contour, (20, 20, 40, 30), (40, 35), 1200, "CAMERA", object_id=1
        )
        self.assertIn("camera", make_observation(detection))

    def test_observer_can_be_playful_about_a_pole(self):
        contour = np.array([[[0, 0]], [[10, 0]], [[10, 80]], [[0, 80]]], dtype=np.int32)
        detection = Detection(
            contour, (20, 20, 10, 80), (25, 60), 800, "POLE", object_id=1
        )
        self.assertIn("hehe", make_observation(detection))


if __name__ == "__main__":
    unittest.main()
