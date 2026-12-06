import unittest
from pathlib import Path

import cv2
import numpy as np

from whoisu.commentary import make_observation
from whoisu.detection import Detection, classify_shape, extract_objects
from whoisu.flow import OpticalFlowPropagator
from whoisu.matching import compare_objects
from whoisu.open_vocabulary import (
    DEFAULT_PROMPTS,
    PERSON_PROMPTS,
    load_prompts,
    normalize_label,
    select_profile_prompts,
)
from whoisu.overlay import render_overlay
from whoisu.yolo import COCO_CLASSES
from whoisu.yolo_world import ESSENTIAL_PROMPTS, prepare_world_prompts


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

    def test_similar_panels_get_a_local_family_link(self):
        contour = np.array(
            [[[0, 0]], [[59, 0]], [[59, 29]], [[0, 29]]],
            dtype=np.int32,
        )
        detections = [
            Detection(contour, (100, 100, 60, 30), (130, 115), 1800, "PANEL"),
            Detection(contour.copy(), (235, 108, 60, 30), (265, 123), 1800, "PANEL"),
        ]
        links = compare_objects(detections)
        self.assertEqual(len(links), 1)
        self.assertEqual((links[0].first, links[0].second), (0, 1))

    def test_similarity_links_do_not_jump_across_the_whole_scene(self):
        contour = np.array(
            [[[0, 0]], [[39, 0]], [[39, 19]], [[0, 19]]],
            dtype=np.int32,
        )
        detections = [
            Detection(contour, (30, 80, 40, 20), (50, 90), 800, "DISPLAY"),
            Detection(contour.copy(), (850, 80, 40, 20), (870, 90), 800, "DISPLAY"),
        ]
        self.assertEqual(compare_objects(detections), [])

    def test_people_are_grouped_without_similarity_spaghetti(self):
        contour = np.array(
            [[[0, 0]], [[19, 0]], [[19, 39]], [[0, 39]]],
            dtype=np.int32,
        )
        detections = [
            Detection(contour, (100, 200, 20, 40), (110, 220), 800, "PERSON"),
            Detection(contour.copy(), (125, 202, 20, 40), (135, 222), 800, "PERSON"),
            Detection(contour.copy(), (150, 201, 20, 40), (160, 221), 800, "PERSON"),
        ]
        self.assertEqual(compare_objects(detections), [])

    def test_similarity_never_crosses_categories(self):
        contour = np.array(
            [[[0, 0]], [[59, 0]], [[59, 29]], [[0, 29]]],
            dtype=np.int32,
        )
        detections = [
            Detection(contour, (100, 100, 60, 30), (130, 115), 1800, "PANEL"),
            Detection(contour.copy(), (165, 100, 60, 30), (195, 115), 1800, "DISPLAY"),
        ]
        self.assertEqual(compare_objects(detections), [])

    def test_overlay_is_deterministic_and_keeps_frame_dimensions(self):
        frame = np.zeros((420, 720, 3), dtype=np.uint8)
        contour = np.array(
            [[[0, 0]], [[59, 0]], [[59, 29]], [[0, 29]]],
            dtype=np.int32,
        )
        detections = [
            Detection(contour, (100, 100, 60, 30), (130, 115), 1800, "PANEL", object_id=1, confidence=0.92),
            Detection(contour.copy(), (235, 108, 60, 30), (265, 123), 1800, "PANEL", object_id=2, confidence=0.88),
        ]
        first = render_overlay(frame, detections)
        second = render_overlay(frame, detections)
        self.assertEqual(first.shape, frame.shape)
        self.assertTrue(np.array_equal(first, second))
        self.assertGreater(int(np.count_nonzero(first)), 0)

    def test_scan_profiles_reduce_large_prompt_lists(self):
        prompts = [f"object category {index}" for index in range(900)]
        fast = select_profile_prompts(prompts, "fast")
        balanced = select_profile_prompts(prompts, "balanced")
        deep = select_profile_prompts(prompts, "deep")
        self.assertEqual(len(fast), 36)
        self.assertEqual(len(balanced), 128)
        self.assertEqual(len(deep), 900)
        self.assertEqual(fast[0], prompts[0])
        self.assertEqual(fast[-1], prompts[-1])

    def test_unknown_scan_profile_is_rejected(self):
        with self.assertRaises(ValueError):
            select_profile_prompts(["person"], "turbo-magic")

    def test_flow_propagation_returns_copies_and_keeps_ids(self):
        frame = np.zeros((120, 160), dtype=np.uint8)
        cv2.rectangle(frame, (40, 35), (85, 85), 255, -1)
        next_frame = np.zeros_like(frame)
        cv2.rectangle(next_frame, (44, 38), (89, 88), 255, -1)
        contour = np.array(
            [[[40, 35]], [[85, 35]], [[85, 85]], [[40, 85]]],
            dtype=np.int32,
        )
        detection = Detection(
            contour, (40, 35, 45, 50), (62, 60), 2250,
            "PERSON", object_id=17, confidence=0.91,
        )
        propagated = OpticalFlowPropagator().propagate(
            frame, next_frame, [detection]
        )
        self.assertEqual(len(propagated), 1)
        self.assertEqual(propagated[0].object_id, 17)
        self.assertIsNot(propagated[0], detection)
        self.assertEqual(detection.bbox, (40, 35, 45, 50))

    def test_flow_propagator_stops_after_lost_frame_budget(self):
        frame = np.zeros((80, 100), dtype=np.uint8)
        contour = np.array(
            [[[20, 20]], [[40, 20]], [[40, 40]], [[20, 40]]],
            dtype=np.int32,
        )
        detection = Detection(
            contour, (20, 20, 20, 20), (30, 30), 400, "PANEL"
        )
        flow = OpticalFlowPropagator(max_lost_frames=1)
        first = flow.propagate(frame, frame, [detection])
        second = flow.propagate(frame, frame, first)
        self.assertEqual(len(first), 1)
        self.assertEqual(second, [])

    def test_yolo_world_fast_vocabulary_contains_essential_objects(self):
        prompts = prepare_world_prompts(Path("prompts/curiosity.txt"), "fast")
        lowered = {item.lower() for item in prompts}
        self.assertTrue(set(ESSENTIAL_PROMPTS).issubset(lowered))
        self.assertLessEqual(len(prompts), 48)
        self.assertIn("person", lowered)
        self.assertIn("panel", lowered)
        self.assertIn("billboard", lowered)

    def test_yolo_world_balanced_profile_is_broader_than_fast(self):
        fast = prepare_world_prompts(Path("prompts/urban-scene.txt"), "fast")
        balanced = prepare_world_prompts(Path("prompts/urban-scene.txt"), "balanced")
        self.assertGreater(len(balanced), len(fast))
        self.assertIn("person", {item.lower() for item in balanced})

    def test_yolo_world_prompt_list_deduplicates_core_classes(self):
        prompts = prepare_world_prompts(None, "fast")
        lowered = [item.lower() for item in prompts]
        self.assertEqual(len(lowered), len(set(lowered)))

    def test_machine_vision_hud_is_visible_on_dense_scene(self):
        frame = np.full((576, 1024, 3), 24, dtype=np.uint8)
        contour = np.array(
            [[[0, 0]], [[49, 0]], [[49, 29]], [[0, 29]]],
            dtype=np.int32,
        )
        families = ["PERSON", "PANEL", "DISPLAY", "CAMERA", "SIGN", "CAR"]
        detections = []
        for index in range(78):
            x = 24 + (index % 13) * 74
            y = 135 + (index // 13) * 62
            family = families[index % len(families)]
            detections.append(
                Detection(
                    contour.copy(),
                    (x, y, 50, 30),
                    (x + 25, y + 15),
                    1500,
                    family,
                    object_id=index + 1,
                    confidence=0.60 + (index % 4) * 0.08,
                )
            )

        rendered = render_overlay(
            frame, detections, profile="BALANCED",
            max_labels=8, max_visible_boxes=90,
        )
        self.assertEqual(rendered.shape, frame.shape)
        self.assertFalse(np.array_equal(rendered, frame))
        # A denser HUD should affect a meaningful number of pixels without
        # changing the original input frame.
        self.assertGreater(np.count_nonzero(rendered != frame), 2500)
        self.assertTrue(np.all(frame == 24))

    def test_machine_vision_hud_supports_small_frame(self):
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        contour = np.array(
            [[[0, 0]], [[29, 0]], [[29, 19]], [[0, 19]]],
            dtype=np.int32,
        )
        detection = Detection(
            contour, (130, 70, 30, 20), (145, 80), 600,
            "CAMERA", object_id=1, confidence=0.9,
        )
        rendered = render_overlay(frame, [detection], profile="FAST")
        self.assertEqual(rendered.shape, frame.shape)


if __name__ == "__main__":
    unittest.main()
