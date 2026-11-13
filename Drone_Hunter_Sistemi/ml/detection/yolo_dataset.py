"""
Goruntu ve termal drone verilerini YOLO formatina ceviren ortak yardimcilar.

YOLO formati: images/<bolum>/<ad>.jpg ve labels/<bolum>/<ad>.txt; her satir
"sinif cx cy w h" (0-1 arasi, goruntu boyutuna oranli). Drone'suz goruntu
icin bos .txt yazilir (negatif ornek: modelin "burada drone yok" demeyi ogrenmesi icin).
"""
from __future__ import annotations

import pathlib
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

SPLITS = ("train", "val", "test")
# COCO olcegi: kucuk < 32x32, orta < 96x96 piksel. Uzak drone'lar "kucuk" olur;
# toplam mAP iyi gorunurken kucukleri kacirmak mumkun, bu yuzden ayri raporlanir.
SMALL_MAX = 32 * 32
MEDIUM_MAX = 96 * 96


def xywh_to_yolo(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> Optional[Tuple[float, float, float, float]]:
    """Sol-ust kose + genislik/yukseklik (piksel) -> normalize merkez. Bozuk kutu icin None."""
    x0, y0 = max(0.0, float(x)), max(0.0, float(y))
    x1, y1 = min(float(img_w), float(x) + float(w)), min(float(img_h), float(y) + float(h))
    if x1 - x0 < 1.0 or y1 - y0 < 1.0:
        return None
    return ((x0 + x1) / 2 / img_w, (y0 + y1) / 2 / img_h, (x1 - x0) / img_w, (y1 - y0) / img_h)


def size_bin(w_px: float, h_px: float) -> str:
    area = float(w_px) * float(h_px)
    if area < SMALL_MAX:
        return "kucuk"
    if area < MEDIUM_MAX:
        return "orta"
    return "buyuk"


def write_sample(out_root: pathlib.Path, split: str, name: str, image, boxes: Sequence[Tuple[float, float, float, float]],
                 cls: int = 0, jpeg_quality: int = 92) -> None:
    """image: kodlanmis JPEG/PNG baytlari ya da numpy (BGR/gri) dizi."""
    import cv2

    img_dir = out_root / "images" / split
    lbl_dir = out_root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    img_path = img_dir / f"{name}.jpg"
    if isinstance(image, (bytes, bytearray)):
        data = bytes(image)
        if data[:3] == b"\xff\xd8\xff":                      # zaten JPEG: yeniden kodlama yok
            img_path.write_bytes(data)
        else:
            arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(str(img_path), arr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    else:
        arr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(str(img_path), arr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    lines = [f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in boxes]
    (lbl_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_data_yaml(out_root: pathlib.Path, names: Sequence[str] = ("drone",)) -> pathlib.Path:
    path = out_root / "data.yaml"
    lines = [f"path: {out_root.resolve().as_posix()}", "train: images/train", "val: images/val"]
    if (out_root / "images" / "test").exists():
        lines.append("test: images/test")
    lines.append("names:")
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def contiguous_val_mask(n: int, val_fraction: float) -> np.ndarray:
    """Son %val_fraction'lik BITISIK blok dogrulama. Video karelerinden gelen veride komsu
    kareler neredeyse ayni oldugu icin rastgele bolme dogrulamayi sisirir."""
    mask = np.zeros(n, dtype=bool)
    k = int(round(n * float(val_fraction)))
    if k > 0:
        mask[n - k:] = True
    return mask


def iou(a, b) -> float:
    """xyxy kutular."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def recall_by_size(gts: Iterable[List[Tuple[float, float, float, float]]],
                   preds: Iterable[List[Tuple[float, float, float, float]]], iou_thr: float = 0.5):
    """Goruntu basina gercek ve tahmin kutulari (xyxy piksel). Boyut grubuna gore yakalama orani
    ve drone'suz goruntulerdeki yanlis alarm sayisi."""
    stats = {b: [0, 0] for b in ("kucuk", "orta", "buyuk")}
    empty_images = false_alarm_images = 0
    for gt, pr in zip(gts, preds):
        if not gt:
            empty_images += 1
            false_alarm_images += int(bool(pr))
            continue
        used = set()
        for g in gt:
            b = size_bin(g[2] - g[0], g[3] - g[1])
            stats[b][1] += 1
            best, best_j = 0.0, None
            for j, p in enumerate(pr):
                if j in used:
                    continue
                v = iou(g, p)
                if v > best:
                    best, best_j = v, j
            if best >= iou_thr:
                used.add(best_j)
                stats[b][0] += 1
    out = {b: {"yakalanan": h, "toplam": n, "recall": round(h / n, 4) if n else None} for b, (h, n) in stats.items()}
    out["bos_goruntu"] = empty_images
    out["bos_goruntude_yanlis_alarm_orani"] = round(false_alarm_images / empty_images, 4) if empty_images else None
    return out
