"""
Svanstrom veri setinin MATLAB etiketlerini (IR_*_LABELS.mat) Python'da okur.

Dosyalar MATLAB Computer Vision Toolbox'in `groundTruth` NESNESINI tasir. scipy.io.loadmat
bunu dogrudan acamaz ("MatlabOpaque" doner): nesnenin ozellikleri dosyanin gizli
`__function_workspace__` alaninda, MCOS denen ikinci bir MAT akisi olarak saklidir.
Burada o akis basina sahte bir MAT basligi eklenerek scipy'nin kendi okuyucusuyla acilir ve
icinden `LabelData` (kare basina sinif -> [x, y, w, h]) alani bulunur.

Dogrulama: IR_DRONE_001 icin 301 karenin 301'inde DRONE kutusu var; kutular videodaki
drone'un ustune oturuyor (gorsel kontrol yapildi). Koordinatlar MATLAB gibi 1'den baslar.
"""
from __future__ import annotations

import io
from typing import Dict, List, Tuple

import numpy as np
import scipy.io as sio

try:
    from scipy.io.matlab._mio5 import MatFile5Reader
except ImportError:                                   # eski scipy
    from scipy.io.matlab.mio5 import MatFile5Reader   # type: ignore

Box = Tuple[float, float, float, float]               # x, y, w, h (0 tabanli piksel)


def _read_function_workspace(path) -> list:
    m = sio.loadmat(str(path))
    if "__function_workspace__" not in m:
        raise ValueError(f"{path}: __function_workspace__ yok; groundTruth nesnesi icermiyor olabilir")
    fws = m["__function_workspace__"].tobytes()
    header = b"MATLAB 5.0 MAT-file".ljust(116, b" ") + b"\x00" * 8 + fws[:4]
    reader = MatFile5Reader(io.BytesIO(header + fws[8:]), struct_as_record=False, squeeze_me=True)
    reader.initialize_read()
    reader.mat_stream.seek(128)
    values = []
    while True:
        try:
            hdr, nxt = reader.read_var_header()
        except Exception:
            break
        values.append(reader.read_var_array(hdr, process=True))
        reader.mat_stream.seek(nxt)
    return values


def _find_gtruth(obj, depth=0):
    if depth > 6:
        return None
    if hasattr(obj, "_fieldnames"):
        if "LabelData" in obj._fieldnames and "LabelDefinitions" in obj._fieldnames:
            return obj
        for f in obj._fieldnames:
            r = _find_gtruth(getattr(obj, f), depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, np.ndarray) and obj.dtype == object:
        for e in obj.ravel():
            r = _find_gtruth(e, depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, np.ndarray) and obj.dtype.names:
        for rec in obj.ravel():
            for e in rec:
                r = _find_gtruth(e, depth + 1)
                if r is not None:
                    return r
    return None


def _as_boxes(value) -> np.ndarray:
    """Bir sinifin kare etiketini (k, 4) diziye cevirir. Iki bicim var:
    eski: dogrudan [x, y, w, h] sayilari; yeni (bazi dosyalarda): {Position: [...], LabelUIDs: ...}
    yapisi ya da bu yapilarin dizisi."""
    if value is None:
        return np.empty((0, 4))
    if hasattr(value, "_fieldnames"):
        return _as_boxes(getattr(value, "Position", None))
    if isinstance(value, np.ndarray) and value.dtype == object:
        parts = [_as_boxes(v) for v in value.ravel()]
        parts = [p for p in parts if p.size]
        return np.vstack(parts) if parts else np.empty((0, 4))
    b = np.asarray(value, dtype=float)
    return b.reshape(-1, 4) if b.size else np.empty((0, 4))


def read_labels(path) -> Tuple[List[str], List[Dict[str, List[Box]]]]:
    """(sinif_adlari, kareler) doner. kareler[i] = {"DRONE": [(x, y, w, h), ...], ...}."""
    gt = None
    for v in _read_function_workspace(path):
        gt = _find_gtruth(v)
        if gt is not None:
            break
    if gt is None:
        raise ValueError(f"{path}: groundTruth.LabelData bulunamadi")
    classes = [str(d.Name) for d in np.atleast_1d(gt.LabelDefinitions)]
    frames: List[Dict[str, List[Box]]] = []
    for fr in np.atleast_1d(gt.LabelData):
        entry: Dict[str, List[Box]] = {}
        for c in classes:
            b = _as_boxes(getattr(fr, c, None))
            if b.size == 0:
                continue
            entry[c] = [(x - 1.0, y - 1.0, w, h) for x, y, w, h in b if w > 0 and h > 0]
        frames.append(entry)
    return classes, frames
