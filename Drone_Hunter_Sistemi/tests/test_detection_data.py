"""Goruntu/termal veri hazirlama ve termal YOLO analizcisi (ultralytics/torch/internet gerektirmez)."""
import json
import pathlib
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ml" / "detection"))
sys.path.insert(0, str(ROOT / "ml" / "vision"))
sys.path.insert(0, str(ROOT / "ml" / "thermal"))

from yolo_dataset import contiguous_val_mask, recall_by_size, size_bin, write_data_yaml, write_sample, xywh_to_yolo  # noqa: E402
import prepare_vision  # noqa: E402
import prepare_thermal  # noqa: E402


class YoloFormatTest(unittest.TestCase):
    def test_xywh_to_yolo_and_clipping(self):
        cx, cy, w, h = xywh_to_yolo(100, 50, 40, 20, 640, 480)
        self.assertAlmostEqual(cx, 120 / 640)
        self.assertAlmostEqual(cy, 60 / 480)
        self.assertAlmostEqual(w, 40 / 640)
        clipped = xywh_to_yolo(620, 470, 40, 40, 640, 480)       # tasan kutu kirpilir
        self.assertAlmostEqual(clipped[2], 20 / 640)
        self.assertIsNone(xywh_to_yolo(10, 10, 0, 5, 640, 480))  # bozuk kutu

    def test_size_bins_and_val_block(self):
        self.assertEqual(size_bin(20, 20), "kucuk")
        self.assertEqual(size_bin(60, 60), "orta")
        self.assertEqual(size_bin(120, 100), "buyuk")
        m = contiguous_val_mask(100, 0.1)
        self.assertEqual(m.sum(), 10)
        self.assertTrue(m[90:].all() and not m[:90].any())

    def test_recall_by_size(self):
        gts = [[(0, 0, 20, 20)], [(0, 0, 200, 200)], []]
        preds = [[], [(5, 5, 200, 200)], [(1, 1, 5, 5)]]
        r = recall_by_size(gts, preds)
        self.assertEqual(r["kucuk"]["recall"], 0.0)
        self.assertEqual(r["buyuk"]["recall"], 1.0)
        self.assertEqual(r["bos_goruntude_yanlis_alarm_orani"], 1.0)


class VisionPrepTest(unittest.TestCase):
    def test_hf_row_to_yolo_files(self):
        img = np.zeros((480, 640, 3), np.uint8)
        ok, jpg = cv2.imencode(".jpg", img)
        row = {"image": {"bytes": jpg.tobytes(), "path": None}, "width": 640, "height": 480,
               "objects": {"bbox": [[281.0, 210.0, 25.0, 19.0]], "category": [0], "area": [475.0], "id": [0]}}
        data, boxes, size = prepare_vision.row_to_sample(row)
        self.assertEqual(size, (640, 480))
        self.assertEqual(len(boxes), 1)
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d)
            write_sample(out, "train", "a", data, boxes)
            write_sample(out, "train", "neg", data, [])
            line = (out / "labels/train/a.txt").read_text().split()
            self.assertEqual(line[0], "0")
            self.assertAlmostEqual(float(line[1]), (281 + 12.5) / 640, places=5)
            self.assertEqual((out / "labels/train/neg.txt").read_text(), "")
            self.assertEqual((out / "images/train/a.jpg").read_bytes()[:3], b"\xff\xd8\xff")
            yaml = write_data_yaml(out).read_text()
            self.assertIn("0: drone", yaml)


def make_ir_sequence(seq_dir: pathlib.Path, n=20, missing=(5, 6, 7)):
    """Sentetik IR dizisi: karanlik zemin, hareket eden parlak 'drone' (kare olarak, ornek bicim 2)."""
    seq_dir.mkdir(parents=True)
    exist, rects = [], []
    for i in range(n):
        frame = np.full((128, 160), 30, np.uint8)
        if i in missing:
            exist.append(0); rects.append([])
        else:
            x, y = 20 + 4 * i, 40
            frame[y:y + 10, x:x + 14] = 220
            exist.append(1); rects.append([x, y, 14, 10])
        cv2.imwrite(str(seq_dir / f"{i:05d}.jpg"), frame)
    (seq_dir / "IR_label.json").write_text(json.dumps({"exist": exist, "gt_rect": rects}))


class ThermalPrepTest(unittest.TestCase):
    def test_sequences_split_by_folder_and_converted(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d) / "anti"
            make_ir_sequence(root / "train" / "seqA")
            make_ir_sequence(root / "test" / "seqB")
            seqs = prepare_thermal.find_sequences(root)
            self.assertEqual(len(seqs), 2)
            self.assertEqual({prepare_thermal.split_of(s[0], root) for s in seqs}, {"train", "test"})
            out = pathlib.Path(d) / "yolo"
            seq_dir, js, video = seqs[[s[0].name for s in seqs].index("seqA")]
            n_img, n_box, n_neg = prepare_thermal.convert_sequence(seq_dir, js, video, out, "train", every=1, neg_every=1)
            self.assertEqual((n_img, n_box, n_neg), (20, 17, 3))
            lbl = (out / "labels/train").glob("*_00000.txt")
            cx, cy = map(float, next(lbl).read_text().split()[1:3])
            self.assertAlmostEqual(cx, (20 + 7) / 160, places=4)

    def test_missing_gt_rect_stops_with_message(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "IR_label.json"
            p.write_text(json.dumps({"boxes": []}))
            with self.assertRaises(SystemExit):
                prepare_thermal.load_labels(p)


class _Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy = np.asarray(xyxy, float)
        self.conf = np.asarray(conf, float)

    def __len__(self):
        return len(self.conf)


class FakeYolo:
    names = {0: "drone", 1: "bird"}

    def __init__(self, xyxy, conf, cls=None):
        b = _Boxes(xyxy, conf)
        b.cls = np.zeros(len(b), int) if cls is None else np.asarray(cls)
        self.r = type("R", (), {"boxes": b})()

    def predict(self, img, **kw):
        self.last_shape = img.shape
        return [self.r]


class ThermalYoloAnalyzerTest(unittest.TestCase):
    def test_event_from_best_box(self):
        from thermal_engine.yolo_analyzer import ThermalYoloAnalyzer
        fake = FakeYolo([[0, 0, 10, 10], [310, 100, 330, 120]], [0.4, 0.9])
        an = ThermalYoloAnalyzer(model=fake)
        event, display = an.analyze_frame(np.zeros((480, 640), np.uint8))   # gri IR kare
        self.assertEqual(fake.last_shape, (480, 640, 3))
        self.assertAlmostEqual(event.angle_deg, 320 / 640 * 180)
        self.assertEqual(event.threat_level, "high")
        self.assertIsNone(event.distance_m)
        self.assertEqual(event.metadata["detections"], 2)

    def test_bird_is_not_a_threat(self):
        from thermal_engine.yolo_analyzer import ThermalYoloAnalyzer
        an = ThermalYoloAnalyzer(model=FakeYolo([[10, 10, 20, 20]], [0.95], cls=[1]))
        event, _ = an.analyze_frame(np.zeros((64, 64, 3), np.uint8))
        self.assertIsNone(event)
        an = ThermalYoloAnalyzer(model=FakeYolo([[10, 10, 20, 20], [40, 40, 50, 50]], [0.95, 0.5], cls=[1, 0]))
        event, _ = an.analyze_frame(np.zeros((64, 64, 3), np.uint8))
        self.assertAlmostEqual(event.confidence, 0.5)
        self.assertEqual(event.metadata["non_drone"], ["bird"])

    def test_no_detection(self):
        from thermal_engine.yolo_analyzer import ThermalYoloAnalyzer
        an = ThermalYoloAnalyzer(model=FakeYolo(np.zeros((0, 4)), []))
        event, _ = an.analyze_frame(np.zeros((64, 64, 3), np.uint8))
        self.assertIsNone(event)

    def test_16bit_frame_is_normalized(self):
        from thermal_engine.yolo_analyzer import ThermalYoloAnalyzer
        fake = FakeYolo(np.zeros((0, 4)), [])
        an = ThermalYoloAnalyzer(model=fake)
        frame = (np.arange(64 * 64, dtype=np.uint16).reshape(64, 64, 1).repeat(3, 2) * 10)
        an.analyze_frame(frame)
        self.assertEqual(fake.last_shape, (64, 64, 3))


if __name__ == "__main__":
    unittest.main(verbosity=1)
