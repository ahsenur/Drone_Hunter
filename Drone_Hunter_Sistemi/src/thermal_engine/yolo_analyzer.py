"""
Egitilmis termal YOLO modeliyle drone tespiti (ml/thermal + ml/detection/train_yolo.py ile uretilir).

Eski ThermalSignatureAnalyzer "esigi asan en buyuk sicak bolge" kuralidir; gunes, insan,
egzoz da sicak oldugu icin drone'a ozgu degildir. Bu sinif, Anti-UAV kizilotesi videolarinda
drone sekliyle egitilmis modeli kullanir; cikti olayi eskisiyle ayni alanlari tasir, boylece
fuzyon tarafinda degisiklik gerekmez.

Not: aci, kamera yatay goruş acisinin 0-180'e esit dagildigi varsayimiyla hesaplanir
(eski kodla ayni). Mesafe tahmini yapilmaz (kutu boyu tek basina guvenilir mesafe vermez).
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import cv2
import numpy as np

from integration import TargetEvent, build_target_event


class ThermalYoloAnalyzer:
    def __init__(self, model_path: Optional[str] = None, confidence: float = 0.35, imgsz: int = 640, model: Any = None) -> None:
        if model is None:
            from ultralytics import YOLO
            model = YOLO(model_path)
        self.model = model
        self.confidence = float(confidence)
        self.imgsz = int(imgsz)

    @staticmethod
    def _to_bgr(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.dtype != np.uint8:                       # 16 bit radyometrik kare -> 8 bit
            frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return frame

    def analyze_frame(self, frame) -> Tuple[Optional[TargetEvent], Any]:
        if frame is None:
            return None, frame
        img = self._to_bgr(frame)
        result = self.model.predict(img, conf=self.confidence, imgsz=self.imgsz, verbose=False)[0]
        display = img.copy()
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return None, display
        confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
        xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
        k = int(np.argmax(confs))
        x0, y0, x1, y1 = map(float, xyxy[k])
        conf = float(confs[k])
        width = display.shape[1]
        cx = (x0 + x1) / 2.0
        cv2.rectangle(display, (int(x0), int(y0)), (int(x1), int(y1)), (0, 140, 255), 2)
        cv2.putText(display, f"drone(IR) {conf:.2f}", (int(x0), max(20, int(y0) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1)
        event = build_target_event(
            source="thermal",
            target_detected=True,
            target_id="thermal_drone",
            angle_deg=(cx / max(width, 1)) * 180.0,
            distance_m=None,
            confidence=conf,
            threat_level="high" if conf >= 0.7 else "medium",
            metadata={"thermal_detector": "yolo", "bbox_xyxy": [round(v, 1) for v in (x0, y0, x1, y1)],
                      "detections": int(len(confs))},
        )
        return event, display
