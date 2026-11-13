"""
Kamera (RGB) drone verisini YOLO formatina hazirlar.

Kaynak: pathikg/drone-detection-dataset (Hugging Face, MIT lisansi). Pawelczyk & Wojtyra (2020)
"Real World Object Detection Dataset for Quadcopter UAV Detection" verisinin COCO bicimli hali:
~51 bin egitim, ~2.6 bin test goruntusu, 640x480, tek sinif (drone), parquet (~4.7 GB).

Dikkat edilenler:
  - Veri YouTube videolarindan kesilmis kareler; komsu kareler cok benzer. Dogrulama kumesi
    her parquet dosyasinin SON %10'luk bitisik blogudur (rastgele degil). Test kumesi veri
    setinin kendi test bolumudur ve egitimde kullanilmaz.
  - Drone'suz kareler varsa bos etiketle tutulur (yanlis alarm ogrenimi icin).
  - --max-train ile egitim alt kumesi alinabilir (zayif GPU / hizli deneme). Alt kume, dosya
    basina esit araliklarla secilir (ilk N kare degil), boylece tum videolar temsil edilir.

Kullanim (proje klasorunden):
    python ml\\vision\\prepare_vision.py --download          # parquet'leri indir (huggingface_hub)
    python ml\\vision\\prepare_vision.py --inspect           # sema ve ornek satir
    python ml\\vision\\prepare_vision.py --max-train 15000   # YOLO formatina cevir
Elle indirdiyseniz parquet'leri %USERPROFILE%\\data\\drone_vision\\raw altina koyun.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "detection"))
from yolo_dataset import contiguous_val_mask, write_data_yaml, write_sample, xywh_to_yolo  # noqa: E402

HOME = pathlib.Path.home()
RAW = HOME / "data" / "drone_vision" / "raw"
OUT = HOME / "data" / "drone_vision" / "yolo"
REPO = "pathikg/drone-detection-dataset"


def download(raw: pathlib.Path) -> None:
    from huggingface_hub import hf_hub_download, list_repo_files
    raw.mkdir(parents=True, exist_ok=True)
    files = [f for f in list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet")]
    print(f"{len(files)} parquet dosyasi indirilecek -> {raw}")
    for f in files:
        hf_hub_download(REPO, f, repo_type="dataset", local_dir=str(raw))
        print("  indirildi:", f)


def parquet_files(raw: pathlib.Path, split: str):
    files = sorted(glob.glob(str(raw / "**" / "*.parquet"), recursive=True))
    return [f for f in files if os.path.basename(f).startswith(split + "-") or f"{os.sep}{split}-" in f
            or f"/{split}/" in f.replace(os.sep, "/")]


def iter_rows(path, columns=None, batch_size=256):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        for row in batch.to_pylist():
            yield row


def row_to_sample(row):
    """HF satiri -> (jpeg_baytlari, [yolo kutulari], (w, h)). Gecersizse None."""
    img = row.get("image")
    data = img.get("bytes") if isinstance(img, dict) else img
    if not data:
        return None
    w, h = int(row.get("width") or 0), int(row.get("height") or 0)
    if not w or not h:
        import cv2
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        h, w = arr.shape[:2]
    objs = row.get("objects") or {}
    boxes = []
    for bbox in objs.get("bbox", []) or []:
        yb = xywh_to_yolo(*bbox, w, h)                      # COCO: [x, y, genislik, yukseklik]
        if yb is not None:
            boxes.append(yb)
    return data, boxes, (w, h)


def inspect(raw):
    for split in ("train", "test"):
        files = parquet_files(raw, split)
        print(f"{split}: {len(files)} dosya")
        if files:
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(files[0])
            print("  sutunlar:", pf.schema_arrow.names, "| satir:", pf.metadata.num_rows)
            row = next(iter_rows(files[0], batch_size=1))
            s = row_to_sample(row)
            print("  ornek: boyut", s[2] if s else None, "kutular", s[1] if s else None,
                  "objects", {k: v for k, v in (row.get("objects") or {}).items() if k != "id"})


def convert(raw, out, max_train, val_fraction):
    # Onceki hazirliktan kalan dosyalar yeni alt kumeye karismasin (Ultralytics etiket onbellegi dahil).
    for sub in ("images", "labels"):
        if (out / sub).exists():
            import shutil
            print(f"eski {out / sub} siliniyor")
            shutil.rmtree(out / sub)
    stats = {"train": [0, 0, 0], "val": [0, 0, 0], "test": [0, 0, 0]}   # goruntu, kutu, bos
    train_files = parquet_files(raw, "train")
    test_files = parquet_files(raw, "test")
    if not train_files:
        raise SystemExit(f"Egitim parquet'i bulunamadi: {raw} (once --download)")
    import pyarrow.parquet as pq
    sizes = [pq.ParquetFile(f).metadata.num_rows for f in train_files]
    total = sum(sizes)
    keep_ratio = 1.0 if not max_train or max_train >= total else max_train / total
    print(f"egitim satiri: {total}, tutulacak oran: {keep_ratio:.3f}")

    for fi, (f, n) in enumerate(zip(train_files, sizes)):
        val_mask = contiguous_val_mask(n, val_fraction)
        # Alt kume orani dogrulamaya da uygulanir; yoksa --max-train 5000 iken dogrulama
        # (51 binin %10'u = ~5 bin) egitimden buyuk olur ve her epoch'u bosuna uzatir.
        step = 1.0 / keep_ratio
        next_keep = {"train": 0.0, "val": float(np.argmax(val_mask)) if val_mask.any() else 0.0}
        for i, row in enumerate(iter_rows(f)):
            split = "val" if val_mask[i] else "train"
            if i < next_keep[split]:
                continue
            next_keep[split] += step
            s = row_to_sample(row)
            if s is None:
                continue
            data, boxes, _ = s
            write_sample(out, split, f"p{fi:02d}_{i:06d}", data, boxes)
            st = stats[split]
            st[0] += 1; st[1] += len(boxes); st[2] += int(not boxes)
        print(f"  {os.path.basename(f)} bitti: {stats}")

    for fi, f in enumerate(test_files):
        for i, row in enumerate(iter_rows(f)):
            s = row_to_sample(row)
            if s is None:
                continue
            data, boxes, _ = s
            write_sample(out, "test", f"t{fi:02d}_{i:06d}", data, boxes)
            st = stats["test"]
            st[0] += 1; st[1] += len(boxes); st[2] += int(not boxes)
    yaml = write_data_yaml(out)
    summary = {k: {"goruntu": v[0], "kutu": v[1], "bos_goruntu": v[2]} for k, v in stats.items()}
    (out / "prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("ozet:", json.dumps(summary, ensure_ascii=False))
    print("data.yaml:", yaml)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--max-train", type=int, default=0, help="0: hepsi")
    ap.add_argument("--val-fraction", type=float, default=0.10)
    a = ap.parse_args()
    raw, out = pathlib.Path(a.raw), pathlib.Path(a.out)
    if a.download:
        download(raw)
    if a.inspect:
        inspect(raw)
        return
    convert(raw, out, a.max_train, a.val_fraction)


if __name__ == "__main__":
    main()
