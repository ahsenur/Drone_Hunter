"""
Termal (kizilotesi) drone verisini YOLO formatina hazirlar.

Kaynak: Anti-UAV (Jiang ve ark., 2021; github.com/ZhaoJ9014/Anti-UAV, MIT). Anti-UAV300 hem RGB hem
IR video icerir; burada yalnizca IR kullanilir. Google Drive'dan elle indirilip acilir.

Beklenen yapi (her dizi bir klasor; test/val/train ust klasorleri varsa bolme onlardan alinir):
    <kok>/<bolum>/<dizi>/infrared.mp4  + infrared.json      (Anti-UAV300)
    <kok>/<dizi>/*.jpg                 + IR_label.json      (kare klasoru bicimi, ornegin Anti-UAV410)
JSON: {"exist": [0/1, ...], "gt_rect": [[x, y, w, h], ...]}  (kare basina; drone yoksa [] ya da exist=0)
Farkli bir bicim gorurse betik anahtarlari yazdirip durur (--inspect ile once bakin).

Dikkat edilenler:
  - Komsu kareler neredeyse ayni: her --every karede bir kare alinir.
  - SIZINTI: bolme DIZI duzeyindedir; ayni videonun kareleri farkli bolumlere dusmez.
    Klasorden bolum bilgisi yoksa dizi adinin ozetine gore %80/%10/%10.
  - Drone'un gorunmedigi kareler (exist=0) bos etiketle tutulur (orani --neg-every ile seyreltilir).

Kullanim:
    python ml\\thermal\\prepare_thermal.py --root %USERPROFILE%\\data\\anti_uav\\Anti-UAV-RGBT --inspect
    python ml\\thermal\\prepare_thermal.py --root %USERPROFILE%\\data\\anti_uav\\Anti-UAV-RGBT --every 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "detection"))
from yolo_dataset import write_data_yaml, write_sample, xywh_to_yolo  # noqa: E402

HOME = pathlib.Path.home()
OUT = HOME / "data" / "drone_thermal" / "yolo"
SPLIT_NAMES = {"train": "train", "training": "train", "val": "val", "validation": "val", "test": "test", "testing": "test"}
IR_JSON = ("infrared.json", "IR_label.json", "ir.json", "IR.json")
IR_VIDEO = ("infrared.mp4", "IR.mp4", "ir.mp4", "infrared.avi")


def find_sequences(root: pathlib.Path):
    """(dizi_klasoru, json_yolu, video_yolu_ya_da_None) listesi."""
    seqs = []
    for js in sorted(root.rglob("*.json")):
        if js.name not in IR_JSON:
            continue
        d = js.parent
        video = next((d / v for v in IR_VIDEO if (d / v).exists()), None)
        if video is None and not any(d.glob("*.jpg")):
            continue
        seqs.append((d, js, video))
    return seqs


def split_of(seq_dir: pathlib.Path, root: pathlib.Path) -> str:
    for part in seq_dir.relative_to(root).parts[:-1]:
        if part.lower() in SPLIT_NAMES:
            return SPLIT_NAMES[part.lower()]
    h = int(hashlib.md5(seq_dir.name.encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


def load_labels(js_path: pathlib.Path):
    data = json.loads(js_path.read_text(encoding="utf-8"))
    if "gt_rect" not in data:
        raise SystemExit(f"{js_path}: 'gt_rect' anahtari yok. Anahtarlar: {list(data)[:10]}")
    rects = data["gt_rect"]
    exist = data.get("exist") or [1 if (r and len(r) == 4 and r[2] > 0 and r[3] > 0) else 0 for r in rects]
    return exist, rects


def iter_frames(seq_dir: pathlib.Path, video):
    import cv2
    if video is not None:
        cap = cv2.VideoCapture(str(video))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield i, frame
            i += 1
        cap.release()
    else:
        for i, p in enumerate(sorted(seq_dir.glob("*.jpg"))):
            yield i, cv2.imread(str(p))


def convert_sequence(seq_dir, js, video, out, split, every=5, neg_every=4, seq_id=0):
    exist, rects = load_labels(js)
    n_img = n_box = n_neg = 0
    neg_seen = 0
    for i, frame in iter_frames(seq_dir, video):
        if i % every or i >= len(rects) or frame is None:
            continue
        h, w = frame.shape[:2]
        r = rects[i]
        box = None
        if exist[i] and r and len(r) == 4:
            box = xywh_to_yolo(*r, w, h)
        if box is None:
            neg_seen += 1
            if neg_seen % neg_every:
                continue
        write_sample(out, split, f"s{seq_id:03d}_{seq_dir.name}_{i:05d}", frame, [box] if box else [])
        n_img += 1
        n_box += int(box is not None)
        n_neg += int(box is None)
    return n_img, n_box, n_neg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="acilmis Anti-UAV klasoru")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--every", type=int, default=5, help="her N karede bir kare")
    ap.add_argument("--neg-every", type=int, default=4, help="drone'suz karelerin 1/N'i tutulur")
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()
    root, out = pathlib.Path(a.root), pathlib.Path(a.out)
    seqs = find_sequences(root)
    if not seqs:
        raise SystemExit(f"{root} altinda IR dizisi bulunamadi (beklenen json adlari: {IR_JSON})")
    if a.inspect:
        counts = {}
        for d, js, v in seqs:
            counts[split_of(d, root)] = counts.get(split_of(d, root), 0) + 1
        d, js, v = seqs[0]
        exist, rects = load_labels(js)
        print(f"{len(seqs)} dizi, bolumler: {counts}")
        print(f"ornek: {d} | video: {v} | kare etiketi: {len(rects)} | drone olan: {sum(exist)} | ilk kutu: "
              f"{next((r for e, r in zip(exist, rects) if e), None)}")
        return
    # Onceki hazirliktan kalan dosyalar yeni alt kumeye karismasin (Ultralytics etiket onbellegi dahil).
    for sub in ("images", "labels"):
        if (out / sub).exists():
            import shutil
            print(f"eski {out / sub} siliniyor")
            shutil.rmtree(out / sub)
    totals = {}
    for k, (d, js, v) in enumerate(seqs):
        split = split_of(d, root)
        n = convert_sequence(d, js, v, out, split, a.every, a.neg_every, seq_id=k)
        t = totals.setdefault(split, [0, 0, 0, 0])
        t[0] += 1; t[1] += n[0]; t[2] += n[1]; t[3] += n[2]
        print(f"[{k + 1}/{len(seqs)}] {split:<5} {d.name}: {n[0]} kare ({n[2]} bos)")
    summary = {s: {"dizi": t[0], "goruntu": t[1], "kutu": t[2], "bos_goruntu": t[3]} for s, t in totals.items()}
    if "val" not in summary or "test" not in summary:
        print("UYARI: val/test bolumu bos; daha fazla dizi gerekebilir.")
    (out / "prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("ozet:", json.dumps(summary, ensure_ascii=False))
    print("data.yaml:", write_data_yaml(out))


if __name__ == "__main__":
    main()
