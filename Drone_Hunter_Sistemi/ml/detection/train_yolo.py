"""
YOLO ince ayari + bagimsiz test degerlendirmesi (kamera ve termal icin ortak).

    python ml\\detection\\train_yolo.py --data %USERPROFILE%\\data\\drone_vision\\yolo\\data.yaml --name vision_drone
    python ml\\detection\\train_yolo.py --data %USERPROFILE%\\data\\drone_thermal\\yolo\\data.yaml --name thermal_drone

Cikti:
  models/<ad>.pt                          (en iyi agirliklar; *.pt git disi)
  experiments/results/<ad>/results.json   (test mAP, precision, recall, boyuta gore yakalama, bos karede yanlis alarm)
  experiments/results/<ad>/*.png          (Ultralytics egitim egrileri, karisiklik matrisi)

Neden ayrica boyuta gore yakalama: uzak drone birkac piksel; toplam mAP iyi gorunurken
kucuk drone'lari kacirmak mumkun. Sistemde asil onemli olan da uzaktaki drone'u erken gormek.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "detection"))
from yolo_dataset import recall_by_size  # noqa: E402


def read_labels(lbl_path: pathlib.Path, w: int, h: int):
    boxes = []
    if lbl_path.exists():
        for line in lbl_path.read_text(encoding="utf-8").split("\n"):
            parts = line.split()
            if len(parts) == 5:
                _, cx, cy, bw, bh = map(float, parts)
                boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def size_eval(model, data_root: pathlib.Path, split: str, imgsz: int, conf: float, limit: int):
    import cv2
    imgs = sorted((data_root / "images" / split).glob("*.jpg"))
    if limit:
        imgs = imgs[:: max(1, len(imgs) // limit)][:limit]
    gts, preds = [], []
    for k in range(0, len(imgs), 32):
        chunk = imgs[k:k + 32]
        results = model.predict([str(p) for p in chunk], imgsz=imgsz, conf=conf, verbose=False)
        for p, r in zip(chunk, results):
            h, w = r.orig_shape
            gts.append(read_labels(data_root / "labels" / split / (p.stem + ".txt"), w, h))
            preds.append([tuple(map(float, b)) for b in r.boxes.xyxy.cpu().numpy()] if r.boxes is not None else [])
    return recall_by_size(gts, preds), len(imgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True, help="vision_drone / thermal_drone")
    ap.add_argument("--model", default="yolov8n.pt", help="baslangic agirliklari (COCO on-egitimli)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=-1, help="-1: GPU bellegine gore otomatik")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--conf", type=float, default=0.25, help="boyut degerlendirmesinde esik")
    ap.add_argument("--eval-limit", type=int, default=3000)
    ap.add_argument("--eval-only", help="egitmeden bu agirliklari degerlendir")
    a = ap.parse_args()

    from ultralytics import YOLO
    import torch

    data_yaml = pathlib.Path(a.data).resolve()
    data_root = data_yaml.parent
    out_dir = ROOT / "experiments" / "results" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"cihaz: {'GPU ' + torch.cuda.get_device_name(0) if device == 0 else 'CPU (yavas olur)'}")

    t0 = time.time()
    if a.eval_only:
        best = pathlib.Path(a.eval_only)
    else:
        model = YOLO(a.model)
        model.train(data=str(data_yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
                    patience=a.patience, device=device, project=str(ROOT / "runs" / "train"), name=a.name,
                    exist_ok=True, seed=0, deterministic=False, plots=True)
        run_dir = ROOT / "runs" / "train" / a.name
        best = run_dir / "weights" / "best.pt"
        for f in ("results.png", "confusion_matrix_normalized.png", "PR_curve.png", "results.csv"):
            if (run_dir / f).exists():
                shutil.copy2(run_dir / f, out_dir / f)
    train_min = (time.time() - t0) / 60

    model = YOLO(str(best))
    split = "test" if (data_root / "images" / "test").exists() else "val"
    m = model.val(data=str(data_yaml), split=split, imgsz=a.imgsz, device=device, plots=False, verbose=False)
    by_size, n_eval = size_eval(model, data_root, split, a.imgsz, a.conf, a.eval_limit)

    results = {
        "name": a.name, "base_model": a.model, "epochs": a.epochs, "imgsz": a.imgsz,
        "train_minutes": round(train_min, 1), "eval_split": split,
        "mAP50": round(float(m.box.map50), 4), "mAP50_95": round(float(m.box.map), 4),
        "precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4),
        "size_eval": {"conf": a.conf, "images": n_eval, **by_size},
    }
    prep = data_root / "prep_summary.json"
    if prep.exists():
        results["data"] = json.loads(prep.read_text(encoding="utf-8"))
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "models").mkdir(exist_ok=True)
    if not a.eval_only:
        shutil.copy2(best, ROOT / "models" / f"{a.name}.pt")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"model: models/{a.name}.pt | sonuclar: {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
