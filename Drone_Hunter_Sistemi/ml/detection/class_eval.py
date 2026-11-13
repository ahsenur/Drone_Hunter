"""
Svanstrom test kumesi icin sisteme yonelik degerlendirme (kare duzeyi):

  - drone_kare_yakalama[mesafe]: drone olan karelerde, drone kutusuyla IoU >= 0.5 ortusen bir
    "drone" tahmini var mi? (CLOSE / MEDIUM / DISTANT ayri)
  - yanlis_drone_alarmi[sinif]: kus / ucak / helikopter videolarinin karelerinde HERHANGI bir
    "drone" tahmini cikma orani. Sistem icin asil onemli yanlis alarm budur.

Ultralytics'in mAP'i kutu duzeyindedir ve siniflar arasi karisikligi tek sayiya gomer;
bu tablo "kusa drone der mi?" sorusunu dogrudan cevaplar.
"""
from __future__ import annotations

from collections import defaultdict

from yolo_dataset import iou


def svanstrom_eval(model, data_root, records, imgsz, conf, drone_cls, iou_thr=0.5):
    from train_yolo import predict_split, read_labels
    by_name = {r["image"]: r for r in records}
    preds = predict_split(model, data_root, "test", imgsz, conf, limit=0)
    hit = defaultdict(lambda: [0, 0])          # mesafe -> [yakalanan, toplam]
    false_alarm = defaultdict(lambda: [0, 0])  # sinif -> [drone denen kare, toplam]
    for p, (h, w), xyxy, cls in preds:
        r = by_name.get(p.stem)
        if r is None:
            continue
        drone_preds = [tuple(map(float, b)) for b, c in zip(xyxy, cls) if int(c) == drone_cls]
        if r["cls"] == "DRONE":
            gts = read_labels(data_root / "labels" / "test" / (p.stem + ".txt"), w, h, cls_filter=drone_cls)
            if not gts:
                continue
            ok = any(iou(g, d) >= iou_thr for g in gts for d in drone_preds)
            hit[r["distance"]][0] += int(ok)
            hit[r["distance"]][1] += 1
        else:
            false_alarm[r["cls"]][0] += int(bool(drone_preds))
            false_alarm[r["cls"]][1] += 1
    fmt = lambda d: {k: {"oran": round(a / n, 4) if n else None, "pay": a, "kare": n} for k, (a, n) in sorted(d.items())}
    return {"conf": conf, "drone_kare_yakalama": fmt(hit), "yanlis_drone_alarmi": fmt(false_alarm)}
