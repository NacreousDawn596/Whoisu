import unittest

import cv2
import numpy as np

from whoisu.detection import classify_shape, extract_objects
from whoisu.matching import compare_objects
from whoisu.overlay import render_overlay


class VisionTests(unittest.TestCase):
    def test_circle_is_classified(self):
        image = np.zeros((220, 220), dtype=np.uint8)
        cv2.circle(image, (110, 110), 55, 255, -1)
        contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self.assertEqual(classify_shape(contours[0]), "CIRCLE")

    def test_similar_circles_are_linked(self):
        frame = np.zeros((320, 520, 3), dtype=np.uint8)
        cv2.circle(frame, (130, 150), 48, (255, 255, 255), 3)
        cv2.circle(frame, (370, 150), 34, (255, 255, 255), 3)
        detections = extract_objects(frame, min_area=100)
        self.assertGreaterEqual(len(detections), 2)
        links = compare_objects(detections, threshold=0.22)
        self.assertTrue(links)

    def test_overlay_does_not_mutate_source(self):
        frame = np.zeros((160, 240, 3), dtype=np.uint8)
        cv2.rectangle(frame, (50, 40), (180, 120), (255, 255, 255), 3)
        original = frame.copy()
        detections = extract_objects(frame, min_area=50)
        rendered = render_overlay(frame, detections)
        self.assertTrue(np.array_equal(frame, original))
        self.assertEqual(rendered.shape, frame.shape)


if __name__ == "__main__":
    unittest.main()
