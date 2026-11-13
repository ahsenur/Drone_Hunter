"""
Akustik drone siniflandirici egitimi (kucuk CNN, log-mel girdi).

Egitim/dogrulama: DADS (prepare_audio.py ciktilari).
Bagimsiz test:   Svanstrom 90 kayit (egitimde hic kullanilmaz).

Raporlananlar:
  - Kisayol testi: yalnizca "etkin sure" ile alinabilen dengeli dogruluk.
    ~%50 civari olmali; yuksekse veri hazirlamada sure ipucu kalmis demektir.
  - DADS dogrulama: dengeli dogruluk, F1, ROC-AUC.
  - Svanstrom: pencere ROC-AUC; klip duzeyinde (20 pencere ortalamasi)
    drone yakalama orani, arka plan ve helikopter yanlis alarm oranlari.

Kullanim (Windows, egitim ortami):
    python ml\\acoustic\\train_acoustic.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from acoustic_engine.cnn_model import AcousticCNN  # noqa: E402

HOME = pathlib.Path.home()


# ---------------------------------------------------------------- metrikler
def roc_auc(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    # esit skorlar icin ortalama sira
    allv = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def binary_metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tpr = tp / max(tp + fn, 1); tnr = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * tpr / max(prec + tpr, 1e-9)
    return {"balanced_acc": round((tpr + tnr) / 2, 4), "recall": round(tpr, 4), "specificity": round(tnr, 4),
            "precision": round(prec, 4), "f1": round(f1, 4), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "auc": round(roc_auc(y, p), 4)}


def shortcut_test(train, val):
    """Yalnizca etkin sureye bakan en iyi esik kurali ne kadar basarili?"""
    d_tr, y_tr = train["dur"], train["y"]
    best_thr, best_acc, best_dir = 0.0, 0.0, 1
    for thr in np.unique(np.quantile(d_tr, np.linspace(0, 1, 201))):
        for direction in (1, -1):
            pred = (direction * (d_tr - thr) < 0).astype(int)   # direction=1: kisa -> drone
            tpr = (pred[y_tr == 1] == 1).mean(); tnr = (pred[y_tr == 0] == 0).mean()
            acc = (tpr + tnr) / 2
            if acc > best_acc:
                best_thr, best_acc, best_dir = thr, acc, direction
    d_va, y_va = val["dur"], val["y"]
    pred = (best_dir * (d_va - best_thr) < 0).astype(int)
    if (y_va == 1).sum() == 0 or (y_va == 0).sum() == 0:
        raise SystemExit("Dogrulama kumesinde iki sinif da yok; prepare_audio.py'yi tekrar calistirin.")
    tpr = (pred[y_va == 1] == 1).mean(); tnr = (pred[y_va == 0] == 0).mean()
    return {"train_balanced_acc": round(float(best_acc), 4), "val_balanced_acc": round(float((tpr + tnr) / 2), 4),
            "threshold_s": float(best_thr)}


# ---------------------------------------------------------------- egitim
def spec_augment(x, n_freq=2, F_max=8, n_time=2, T_max=6):
    b, _, nf, nt = x.shape
    fill = x.mean(dim=(2, 3), keepdim=True)          # maske degeri: ornegin kendi ortalamasi
    x = x.clone()
    for _ in range(n_freq):
        w = torch.randint(0, F_max + 1, (b,), device=x.device)
        s = (torch.rand(b, device=x.device) * (nf - w)).long()
        idx = torch.arange(nf, device=x.device)[None, :]
        m = (idx >= s[:, None]) & (idx < (s + w)[:, None])
        x = torch.where(m[:, None, :, None], fill, x)
    for _ in range(n_time):
        w = torch.randint(0, T_max + 1, (b,), device=x.device)
        s = (torch.rand(b, device=x.device) * (nt - w)).long()
        idx = torch.arange(nt, device=x.device)[None, :]
        m = (idx >= s[:, None]) & (idx < (s + w)[:, None])
        x = torch.where(m[:, None, None, :], fill, x)
    return x


def mix_background(xb, yb, X_neg, p=0.5, snr_db=(-5.0, 20.0)):
    """Drone orneklerinin bir kismina rastgele bir drone'suz ornek ekler (guc alaninda).
    Gercekte drone sesi her zaman bir arka plan gurultusu ustunde duyulur; DADS'taki
    drone klipleri ise cogunlukla temiz. Bu, farkli ortamlara genellemeyi arttirir."""
    sel = (yb > 0.5) & (torch.rand(len(yb), device=xb.device) < p)
    k = int(sel.sum())
    if k == 0:
        return xb
    j = torch.randint(0, len(X_neg), (k,))
    bg = X_neg[j].float().unsqueeze(1).to(xb.device)
    sig = xb[sel]
    p_sig = sig.exp().mean(dim=(1, 2, 3), keepdim=True)
    p_bg = bg.exp().mean(dim=(1, 2, 3), keepdim=True)
    snr = torch.empty(k, 1, 1, 1, device=xb.device).uniform_(*snr_db)
    gain = p_sig / (p_bg * 10 ** (snr / 10.0))
    xb = xb.clone()
    xb[sel] = torch.log(sig.exp() + gain * bg.exp() + 1e-6)
    return xb


def eq_augment(x, p=0.8, tilt_db=6.0, lp_prob=0.5):
    """Mikrofon frekans tepkisi ve mesafe (havada yuksek frekans sonumu) farklarini taklit eder.
    log-mel uzayinda: rastgele spektral egim + rastgele yumusak alcak geciren."""
    b, _, nf, _ = x.shape
    dev = x.device
    ln_db = float(np.log(10.0) / 10.0)                     # dB -> dogal log guc
    on = (torch.rand(b, device=dev) < p).float()[:, None, None, None]
    ramp = torch.linspace(-1.0, 1.0, nf, device=dev)[None, None, :, None]
    tilt = torch.empty(b, 1, 1, 1, device=dev).uniform_(-tilt_db, tilt_db) * ln_db
    x = x + on * tilt * ramp
    lp_on = (torch.rand(b, device=dev) < lp_prob).float()[:, None, None, None]
    cut = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.4 * nf, nf)
    slope = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.3, 1.5) * ln_db      # bant basina dB
    bins = torch.arange(nf, device=dev).float()[None, None, :, None]
    x = x - lp_on * slope * torch.relu(bins - cut)
    return x


# ---------------------------------------------------------------- Svanstrom
def svanstrom_split(test):
    """Klip duzeyinde sabit bolme: her sinifta dosya adina gore ilk yari 'uyarlama', ikinci yari 'test'.
    Bitisik bolme, ayni oturumdan gelen komsu numarali kayitlarin iki tarafa dagilmasini azaltir."""
    files = test["files"]
    adapt, held = [], []
    for c in ("DRONE", "BACKGROUND", "HELICOPTER"):
        ids = sorted([i for i, f in enumerate(files) if str(f).upper().startswith(c)], key=lambda i: str(files[i]))
        h = len(ids) // 2
        adapt += ids[:h]
        held += ids[h:]
    return np.array(adapt), np.array(held)


def eval_svanstrom(pt, test, clip_ids=None):
    clips = np.unique(test["clip"]) if clip_ids is None else np.asarray(clip_ids)
    wmask = np.isin(test["clip"], clips)
    clip_p = np.array([pt[test["clip"] == c].mean() for c in clips])
    clip_cls = np.array([test["cls"][test["clip"] == c][0] for c in clips])
    per_class = {}
    for c in ("DRONE", "BACKGROUND", "HELICOPTER"):
        sel = clip_cls == c
        per_class[c] = {"clips": int(sel.sum()), "predicted_drone": int((clip_p[sel] >= 0.5).sum()),
                        "mean_prob": round(float(clip_p[sel].mean()), 4) if sel.any() else None}
    rate = lambda c: round(per_class[c]["predicted_drone"] / max(per_class[c]["clips"], 1), 4)
    return {
        "n_clips": int(len(clips)),
        "window_auc": round(roc_auc(test["y"][wmask], pt[wmask]), 4),
        "clip_auc": round(roc_auc((clip_cls == "DRONE").astype(int), clip_p), 4),
        "drone_recall_clip": rate("DRONE"),
        "background_false_alarm_clip": rate("BACKGROUND"),
        "helicopter_false_alarm_clip": rate("HELICOPTER"),
        "per_class_clips": per_class,
    }, clip_p, clip_cls


@torch.no_grad()
def predict(model, X, device, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs].astype(np.float32)).unsqueeze(1).to(device)
        out.append(torch.sigmoid(model(xb)).float().cpu().numpy().ravel())
    return np.concatenate(out) if out else np.zeros(0)


def load(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(HOME / "data" / "acoustic_prep"))
    ap.add_argument("--out-dir", default=str(ROOT / "experiments" / "results" / "acoustic"))
    ap.add_argument("--tag", default="base")
    ap.add_argument("--frontend", default="cmn", choices=["cmn", "pcen"])
    ap.add_argument("--eq-aug", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out_dir = pathlib.Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    model_path = ROOT / "models" / f"acoustic_cnn_{a.tag}.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    dd = pathlib.Path(a.data_dir)
    train, val, test = load(dd / "dads_train.npz"), load(dd / "dads_val.npz"), load(dd / "svanstrom_test.npz")
    print(f"[{a.tag}] frontend={a.frontend} eq_aug={a.eq_aug}")
    print(f"egitim {len(train['y'])} pencere (drone {int(train['y'].sum())}), "
          f"dogrulama {len(val['y'])} (drone {int(val['y'].sum())}), Svanstrom {len(test['y'])}")

    sc = shortcut_test(train, val)
    print(f"Kisayol testi (yalnizca sure): dogrulama dengeli dogruluk {sc['val_balanced_acc']:.3f}  (0.5 = bilgi yok)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("cihaz:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    model = AcousticCNN(frontend=a.frontend).to(device)
    n_pos = float(train["y"].sum()); n_neg = float(len(train["y"]) - n_pos)
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    steps = a.epochs * int(np.ceil(len(train["y"]) / a.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)

    Xtr = torch.from_numpy(train["X"])          # float16, CPU'da kalir
    ytr = torch.from_numpy(train["y"].astype(np.float32))
    Xneg = Xtr[ytr < 0.5]
    history, best = [], (-1.0, None)
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr))
        t0, tot = time.time(), 0.0
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            xb = Xtr[idx].float().unsqueeze(1).to(device, non_blocking=True)
            yb = ytr[idx].to(device)
            xb = mix_background(xb, yb, Xneg)
            if a.eq_aug:
                xb = eq_augment(xb)
            xb = spec_augment(xb)
            loss = F.binary_cross_entropy_with_logits(model(xb).squeeze(1), yb, pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += float(loss.detach()) * len(idx)
        pv = predict(model, val["X"], device)
        m = binary_metrics(val["y"], pv)
        history.append({"epoch": ep, "train_loss": tot / len(ytr), **{f"val_{k}": v for k, v in m.items()}})
        print(f"epoch {ep:2d}  kayip {tot / len(ytr):.4f}  dogrulama: dengeli dogr {m['balanced_acc']:.3f} "
              f"F1 {m['f1']:.3f} AUC {m['auc']:.3f}  ({time.time() - t0:.0f} sn)")
        if m["balanced_acc"] > best[0]:
            best = (m["balanced_acc"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            torch.save({"state_dict": best[1], "epoch": ep, "val": m, "frontend": a.frontend, "tag": a.tag,
                        "features": "logmel 64x51, 16kHz, 0.5s, src/acoustic_engine/features.py"}, model_path)

    model.load_state_dict(best[1])
    val_m = binary_metrics(val["y"], predict(model, val["X"], device))
    pt = predict(model, test["X"], device)
    _, held = svanstrom_split(test)
    sv_all, clip_p, clip_cls = eval_svanstrom(pt, test)
    sv_held, _, _ = eval_svanstrom(pt, test, held)
    results = {"tag": a.tag, "frontend": a.frontend, "eq_aug": a.eq_aug, "shortcut_test": sc,
               "dads_val_best": val_m, "svanstrom_all90": sv_all, "svanstrom_test_half": sv_held,
               "history": history, "n_params": sum(p.numel() for p in model.parameters()), "device": device}
    with open(out_dir / f"acoustic_results_{a.tag}.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    print(f"\n=== SONUC [{a.tag}] ===")
    print(f"DADS dogrulama: dengeli dogr {val_m['balanced_acc']:.3f}  F1 {val_m['f1']:.3f}  AUC {val_m['auc']:.3f}")
    for name, r in (("Svanstrom 90 kayit", sv_all), ("Svanstrom test yarisi (45)", sv_held)):
        print(f"{name}: pencere AUC {r['window_auc']:.3f}, klip AUC {r['clip_auc']:.3f}, drone yakalama "
              f"{r['drone_recall_clip']:.2f}, arka plan yanlis alarm {r['background_false_alarm_clip']:.2f}, "
              f"helikopter yanlis alarm {r['helicopter_false_alarm_clip']:.2f}")
    print(f"Model: {model_path}")
    plot(history, sv_all["per_class_clips"], clip_p, clip_cls, out_dir, a.tag)


def plot(history, per_class, clip_p, clip_cls, out_dir, tag="base"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    ep = [h["epoch"] for h in history]
    a1.plot(ep, [h["train_loss"] for h in history], color="#52606d", label="egitim kaybi")
    a1b = a1.twinx()
    a1b.plot(ep, [h["val_balanced_acc"] for h in history], color="#2f9e6e", label="DADS dogrulama dengeli dogr.")
    a1b.set_ylim(0.5, 1.0)
    a1.set_xlabel("epoch"); a1.set_ylabel("kayip"); a1b.set_ylabel("dengeli dogruluk")
    a1.set_title("Egitim")
    h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a1b.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, fontsize=8, frameon=False, loc="center right")
    colors = {"DRONE": "#2f9e6e", "BACKGROUND": "#9aa5b1", "HELICOPTER": "#d64545"}
    for i, c in enumerate(("DRONE", "BACKGROUND", "HELICOPTER")):
        v = clip_p[clip_cls == c]
        a2.scatter(np.full(len(v), i) + np.random.uniform(-0.15, 0.15, len(v)), v, s=22, color=colors[c], alpha=0.8)
    a2.axhline(0.5, color="#1f2933", lw=0.8, ls="--")
    a2.set_xticks([0, 1, 2], ["drone", "arka plan", "helikopter"])
    a2.set_ylabel("drone olasiligi (klip ortalamasi)")
    a2.set_ylim(-0.02, 1.02)
    a2.set_title(f"Svanstrom kayitlari, egitimde gorulmedi [{tag}]")
    for ax in (a1, a2):
        ax.spines[["top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / f"acoustic_results_{tag}.png", dpi=140)


if __name__ == "__main__":
    main()
