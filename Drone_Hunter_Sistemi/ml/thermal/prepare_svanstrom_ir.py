"""
Svanstrom videolarini YOLO formatina hazirlar: kizilotesi (--sensor IR, varsayilan) ya da
normal kamera (--sensor V; 285 video, 640x512).

Kaynak: Svanstrom, Alonso-Fernandez, Englund, "A dataset for multi-sensor drone detection",
Data in Brief 39 (2021), Zenodo 10.5281/zenodo.5500576. 365 IR video (320x256, 30 FPS, ~10 sn):
DRONE, BIRD, AIRPLANE, HELICOPTER; etiketler MATLAB groundTruth (svanstrom_labels.py okur).

Neden 4 sinif: model kus/ucak/helikopteri drone'dan AYIRMAYI ogrenir; sistemde yalnizca
"drone" tehdit sayilir. Boylece "drone olmayan ucan cisme drone deme" orani olculebilir.

Bolme (sizinti onlemi): ayni video hep tek bolumde. Her (sinif, mesafe) grubunda videolar
numara sirasiyla dizilir ve BITISIK bloklara ayrilir (%70 egitim, %15 dogrulama, %15 test);
ardisik numarali videolar cogu zaman ayni ucusa ait oldugu icin rastgele bolmeden daha durust.
Mesafe sinifi (CLOSE/MEDIUM/DISTANT) Video_dataset_description.xlsx'ten okunur.

    python ml\\thermal\\prepare_svanstrom_ir.py --root %USERPROFILE%\\data\\svanstrom --inspect
    python ml\\thermal\\prepare_svanstrom_ir.py --root %USERPROFILE%\\data\\svanstrom --every 5
    python ml\\thermal\\prepare_svanstrom_ir.py --sensor V --every 5        # normal kamera
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "detection"))
sys.path.insert(0, str(ROOT / "ml" / "thermal"))
from yolo_dataset import write_data_yaml, write_sample, xywh_to_yolo  # noqa: E402
from svanstrom_labels import read_labels  # noqa: E402

HOME = pathlib.Path.home()
OUT = {"IR": HOME / "data" / "drone_thermal_svanstrom" / "yolo",
       "V": HOME / "data" / "drone_vision_svanstrom" / "yolo"}
CLASSES = ["drone", "bird", "airplane", "helicopter"]          # YOLO sinif sirasi (0 = drone)
def find_videos(root: pathlib.Path, sensor: str = "IR"):
    name_re = re.compile(rf"^{sensor}_(DRONE|BIRD|AIRPLANE|HELICOPTER)_(\d+)\.mp4$", re.I)
    vids = []
    for mp4 in sorted(root.rglob(f"{sensor}_*.mp4")):
        m = name_re.search(mp4.name)
        lab = mp4.with_name(mp4.stem + "_LABELS.mat")
        if m and lab.exists():
            vids.append({"video": mp4, "labels": lab, "cls": m.group(1).upper(), "num": int(m.group(2))})
    return vids


def read_description(root: pathlib.Path, sensor: str = "IR"):
    """(sinif, numara) -> {"distance": ..., "drone_type": ...} (yalnizca o sensorun satirlari)."""
    xlsx = next(root.rglob("Video_dataset_description.xlsx"), None)
    if xlsx is None:
        print("UYARI: Video_dataset_description.xlsx bulunamadi; mesafe bilgisi olmadan devam")
        return {}
    import openpyxl
    ws = openpyxl.load_workbook(xlsx, read_only=True).worksheets[0]
    meta = {}
    for row in list(ws.iter_rows(values_only=True))[1:]:
        if not row or str(row[0]).strip().upper() != sensor:
            continue
        meta[(str(row[1]).strip().upper(), int(row[2]))] = {
            "distance": str(row[3]).strip().upper() if row[3] else "UNKNOWN",
            "drone_type": row[5] if len(row) > 5 else None,
        }
    return meta


def assign_splits(videos, meta, fractions=(0.70, 0.15, 0.15)):
    groups = defaultdict(list)
    for v in videos:
        v["distance"] = meta.get((v["cls"], v["num"]), {}).get("distance", "UNKNOWN")
        v["drone_type"] = meta.get((v["cls"], v["num"]), {}).get("drone_type")
        groups[(v["cls"], v["distance"])].append(v)
    for g in groups.values():
        g.sort(key=lambda v: v["num"])
        n = len(g)
        n_test = max(1, round(n * fractions[2])) if n >= 3 else 0
        n_val = max(1, round(n * fractions[1])) if n >= 3 else 0
        n_train = n - n_val - n_test
        for i, v in enumerate(g):
            v["split"] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return videos


def convert_video(v, out, every):
    import cv2
    _, frames = read_labels(v["labels"])
    cap = cv2.VideoCapture(str(v["video"]))
    i = n_img = n_box = 0
    records = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0 and i < len(frames):
            h, w = frame.shape[:2]
            boxes, classes = [], []
            for cname, blist in frames[i].items():
                cid = CLASSES.index(cname.lower())
                for b in blist:
                    yb = xywh_to_yolo(*b, w, h)
                    if yb is not None:
                        boxes.append(yb); classes.append(cid)
            name = f"{v['cls'].lower()}_{v['num']:03d}_{i:04d}"
            write_sample_multi(out, v["split"], name, frame, boxes, classes)
            records.append({"image": name, "cls": v["cls"], "num": v["num"], "distance": v["distance"],
                            "drone_type": v["drone_type"], "boxes": len(boxes)})
            n_img += 1; n_box += len(boxes)
        i += 1
    cap.release()
    return n_img, n_box, records


def write_sample_multi(out, split, name, frame, boxes, classes):
    """write_sample tek sinif yazar; burada her kutunun kendi sinifi var."""
    write_sample(out, split, name, frame, [])
    lines = [f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for c, (cx, cy, bw, bh) in zip(classes, boxes)]
    (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HOME / "data" / "svanstrom"))
    ap.add_argument("--sensor", choices=["IR", "V"], default="IR")
    ap.add_argument("--out", default=None, help="varsayilan: sensore gore ~/data/drone_*_svanstrom/yolo")
    ap.add_argument("--every", type=int, default=5, help="her N karede bir kare (30 FPS -> 6 kare/sn)")
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    out = pathlib.Path(a.out) if a.out else OUT[a.sensor]
    videos = find_videos(root, a.sensor)
    if not videos:
        raise SystemExit(f"{root} altinda {a.sensor}_*.mp4 + _LABELS.mat bulunamadi")
    meta = read_description(root, a.sensor)
    assign_splits(videos, meta)

    table = defaultdict(lambda: defaultdict(int))
    for v in videos:
        table[v["split"]][f"{v['cls']}/{v['distance']}"] += 1
    if a.inspect:
        classes, frames = read_labels(videos[0]["labels"])
        n_obj = sum(len(b) for f in frames for b in f.values())
        print(f"{len(videos)} {a.sensor} video. Ornek: {videos[0]['video'].name} -> siniflar {classes}, "
              f"{len(frames)} kare, {n_obj} kutu, ilk kare {frames[0]}")
        for s in ("train", "val", "test"):
            print(f"  {s:<5} {sum(table[s].values()):>3} video: {dict(sorted(table[s].items()))}")
        return

    for sub in ("images", "labels"):
        if (out / sub).exists():
            import shutil
            print(f"eski {out / sub} siliniyor")
            shutil.rmtree(out / sub)
    stats = defaultdict(lambda: [0, 0, 0])
    test_records = []
    for k, v in enumerate(videos):
        n_img, n_box, recs = convert_video(v, out, a.every)
        st = stats[v["split"]]
        st[0] += 1; st[1] += n_img; st[2] += n_box
        if v["split"] == "test":
            test_records += recs
        if k % 25 == 0:
            print(f"[{k + 1}/{len(videos)}] {v['video'].name} -> {v['split']} ({n_img} kare)")
    summary = {s: {"video": st[0], "goruntu": st[1], "kutu": st[2],
                   "dagilim": dict(sorted(table[s].items()))} for s, st in stats.items()}
    (out / "prep_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "test_meta.json").write_text(json.dumps(test_records, ensure_ascii=False), encoding="utf-8")
    print("ozet:", json.dumps({s: {k: v for k, v in d.items() if k != "dagilim"} for s, d in summary.items()}))
    print("data.yaml:", write_data_yaml(out, CLASSES))


if __name__ == "__main__":
    main()
