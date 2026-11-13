"""
Az ornekle hedef ortama uyarlama (few-shot fine-tuning).

Svanstrom 90 kaydi klip duzeyinde ikiye bolunur (svanstrom_split):
  - uyarlama yarisi (her siniftan 15 kayit): ince ayarda kullanilir
  - test yarisi (her siniftan 15 kayit): YALNIZCA olcum icin
Ayni kayittan cikan pencereler asla iki tarafa dagilmaz. Ince ayar sirasinda
DADS orneklerinden de karistirilir ki model DADS'ta ogrendigini unutmasin.

Raporlanan karsilastirma (ayni test yarisinda):
  uyarlama oncesi  vs  uyarlama sonrasi

Kullanim:
    python ml\\acoustic\\adapt_acoustic.py --tag pcen_eq
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from acoustic_engine.cnn_model import AcousticCNN  # noqa: E402
from train_acoustic import (  # noqa: E402
    HOME, binary_metrics, eq_augment, eval_svanstrom, load, mix_background, predict, spec_augment,
    svanstrom_split,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="train_acoustic.py ile egitilen modelin etiketi")
    ap.add_argument("--data-dir", default=str(HOME / "data" / "acoustic_prep"))
    ap.add_argument("--out-dir", default=str(ROOT / "experiments" / "results" / "acoustic"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    ckpt_path = ROOT / "models" / f"acoustic_cnn_{a.tag}.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)   # kendi dosyamiz
    frontend = ckpt.get("frontend", "cmn")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AcousticCNN(frontend=frontend).to(device)
    model.load_state_dict(ckpt["state_dict"])

    dd = pathlib.Path(a.data_dir)
    train, val, test = load(dd / "dads_train.npz"), load(dd / "dads_val.npz"), load(dd / "svanstrom_test.npz")
    adapt_clips, held_clips = svanstrom_split(test)
    am = np.isin(test["clip"], adapt_clips)
    Xa = torch.from_numpy(test["X"][am])
    ya = torch.from_numpy(test["y"][am].astype(np.float32))
    print(f"[{a.tag}] uyarlama: {len(adapt_clips)} kayit / {int(am.sum())} pencere, "
          f"test: {len(held_clips)} kayit (uyarlamada kullanilmaz)")

    before, _, _ = eval_svanstrom(predict(model, test["X"], device), test, held_clips)

    Xd = torch.from_numpy(train["X"])
    yd = torch.from_numpy(train["y"].astype(np.float32))
    Xneg = Xd[yd < 0.5]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    half = a.batch // 2
    steps_per_epoch = max(1, int(np.ceil(len(ya) / half)) * 2)
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for _ in range(steps_per_epoch):
            ia = torch.from_numpy(rng.integers(0, len(ya), half))
            idd = torch.from_numpy(rng.integers(0, len(yd), half))
            xb = torch.cat([Xa[ia], Xd[idd]]).float().unsqueeze(1).to(device)
            yb = torch.cat([ya[ia], yd[idd]]).to(device)
            xb = mix_background(xb, yb, Xneg, p=0.3)
            if frontend == "pcen":
                xb = eq_augment(xb)
            xb = spec_augment(xb)
            loss = F.binary_cross_entropy_with_logits(model(xb).squeeze(1), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
        print(f"  uyarlama epoch {ep}: kayip {tot / steps_per_epoch:.4f}")

    pt = predict(model, test["X"], device)
    after, _, _ = eval_svanstrom(pt, test, held_clips)
    dads_after = binary_metrics(val["y"], predict(model, val["X"], device))
    out_path = ROOT / "models" / f"acoustic_cnn_{a.tag}_adapted.pt"
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "frontend": frontend, "tag": f"{a.tag}_adapted",
                "adapted_on": "Svanstrom adapt half (svanstrom_split)",
                "features": ckpt.get("features")}, out_path)
    res = {"tag": a.tag, "adapt_clips": int(len(adapt_clips)), "test_clips": int(len(held_clips)),
           "svanstrom_test_half_before": before, "svanstrom_test_half_after": after,
           "dads_val_after_adaptation": dads_after}
    out_dir = pathlib.Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"adapt_results_{a.tag}.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    for name, r in (("once", before), ("sonra", after)):
        print(f"Svanstrom test yarisi, uyarlama {name}: klip AUC {r['clip_auc']:.3f}, drone yakalama "
              f"{r['drone_recall_clip']:.2f}, arka plan yanlis alarm {r['background_false_alarm_clip']:.2f}, "
              f"helikopter yanlis alarm {r['helicopter_false_alarm_clip']:.2f}")
    print(f"DADS dogrulama (uyarlama sonrasi, unutma kontrolu): dengeli dogr {dads_after['balanced_acc']:.3f}")


if __name__ == "__main__":
    main()
