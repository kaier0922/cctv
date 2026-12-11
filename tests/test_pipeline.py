import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import Face, Tracks, estimate_heads_from_people, fail_closed, filter_person_detections, overlay_avatar, render_safe_frame


class PipelineTests(unittest.TestCase):
    def test_fail_closed_changes_frame(self):
        frame = np.random.default_rng(7).integers(0, 255, (120, 160, 3), dtype=np.uint8)
        out = fail_closed(frame.copy())
        self.assertEqual(out.shape, frame.shape)
        self.assertFalse(np.array_equal(out, frame))

    def test_avatar_overlay_changes_head_region(self):
        frame = np.full((160, 160, 3), 120, dtype=np.uint8)
        before = frame.copy()
        overlay_avatar(frame, Face(55, 45, 45, 50, avatar=0))
        self.assertFalse(np.array_equal(frame, before))

    def test_track_keeps_avatar_when_face_moves(self):
        tracks = Tracks()
        first = tracks.update([Face(20, 20, 50, 50)], 1.0)[0]
        avatar, track_id = first.avatar, first.track_id
        moved = tracks.update([Face(23, 21, 50, 50)], 1.1)[0]
        self.assertEqual((moved.avatar, moved.track_id), (avatar, track_id))

    def test_person_without_matching_face_mosaics_entire_frame(self):
        frame = np.random.default_rng(11).integers(0, 255, (120, 160, 3), dtype=np.uint8)
        out, closed = render_safe_frame(frame.copy(), [Face(30, 20, 40, 45)], np.empty((0, 13)))
        self.assertTrue(closed)
        self.assertFalse(np.array_equal(out, frame))

    def test_matching_person_and_face_gets_avatar_overlay(self):
        frame = np.full((120, 160, 3), 120, dtype=np.uint8)
        out, closed = render_safe_frame(frame.copy(), [Face(30, 20, 40, 45)], np.zeros((1, 13)))
        self.assertFalse(closed)
        self.assertFalse(np.array_equal(out, frame))

    def test_person_box_produces_head_estimate(self):
        row = np.array([[20, 10, 100, 150, 60, 95, 60, 70, 60, 62, 60, 40, .8]], dtype=np.float32)
        heads = estimate_heads_from_people(row)
        self.assertEqual(len(heads), 1)
        self.assertGreater(heads[0].h, 0)

    def test_invalid_person_box_fails_closed(self):
        row = np.array([[20, 150, 100, 10, 60, 50, 60, 70, 60, 62, 60, 40, .8]], dtype=np.float32)
        self.assertEqual(estimate_heads_from_people(row), [])

    def test_malformed_person_boxes_are_ignored(self):
        rows = np.array([[20, 40, 80, 120] + [50]*8 + [.9],
                         [20, 120, 80, 40] + [50]*8 + [.9]], dtype=np.float32)
        valid = filter_person_detections(rows, 160, 120)
        self.assertEqual(len(valid), 1)


if __name__ == "__main__":
    unittest.main()
