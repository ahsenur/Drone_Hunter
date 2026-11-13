"""Akustik deneylerin ozet tablosu (hepsi ayni Svanstrom test yarisinda, 45 kayit)."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / "experiments" / "results" / "acoustic"


def row(name, dads, r):
    return (f"| {name} | {dads} | {r['clip_auc']:.3f} | {r['drone_recall_clip']:.2f} | "
            f"{r['background_false_alarm_clip']:.2f} | {r['helicopter_false_alarm_clip']:.2f} |")


def main():
    lines = ["| Model | DADS dogrulama (dengeli dogr.) | Svanstrom klip AUC | Drone yakalama | "
             "Arka plan yanlis alarm | Helikopter yanlis alarm |",
             "|---|---|---|---|---|---|"]
    for tag, label in (("base", "Temel (CMN)"), ("pcen_eq", "PCEN + EQ artirma")):
        p = RES / f"acoustic_results_{tag}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        lines.append(row(label, f"{r['dads_val_best']['balanced_acc']:.3f}", r["svanstrom_test_half"]))
        q = RES / f"adapt_results_{tag}.json"
        if q.exists():
            ad = json.loads(q.read_text(encoding="utf-8"))
            lines.append(row(f"{label} + 45 kayitla uyarlama",
                             f"{ad['dads_val_after_adaptation']['balanced_acc']:.3f}",
                             ad["svanstrom_test_half_after"]))
    text = "\n".join(lines)
    (RES / "comparison.md").write_text(
        "Tum Svanstrom sutunlari ayni 45 kayitlik test yarisinda (uyarlamada kullanilmadi). Esik 0.5.\n\n"
        + text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
