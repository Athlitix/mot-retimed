"""MOT-format GT and frame access, from extracted folders or straight from the zips on disk.

Layouts (docs/DATASETS.md §1):
  DanceTrack val/test   data/DanceTrack/<split>/<seq>/{gt/gt.txt,seqinfo.ini,img1/*.jpg}
  DanceTrack train      data/DanceTrack/train{1,2}.zip :: train{1,2}/<seq>/...
  SportsMOT val/test    data/SportsMOT/<split>/<seq>/...
  SportsMOT train       data/SportsMOT/_download/sportsmot.zip :: sportsmot_publish/dataset/train/<seq>/...
  MOT17 train           data/MOT17/train/MOT17-XX-FRCNN/...   (one detector copy per sequence)
"""
from __future__ import annotations

import configparser
import io
import os
import threading
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"

ZIPS = {
    ("dancetrack", "train"): [(DATA / "DanceTrack" / "train1.zip", "train1/"),
                              (DATA / "DanceTrack" / "train2.zip", "train2/")],
    ("sportsmot", "train"): [(DATA / "SportsMOT" / "_download" / "sportsmot.zip",
                              "sportsmot_publish/dataset/train/")],
}
FOLDERS = {
    ("dancetrack", "val"): DATA / "DanceTrack" / "val",
    ("sportsmot", "val"): DATA / "SportsMOT" / "val",
    ("mot17", "train"): DATA / "MOT17" / "train",
}

_zip_local = threading.local()


def _zip(path: Path) -> zipfile.ZipFile:
    """One ZipFile handle per (process, thread, path); ZipFile is not thread-safe for concurrent reads."""
    cache = getattr(_zip_local, "cache", None)
    if cache is None or getattr(_zip_local, "pid", None) != os.getpid():  # fork-safe
        cache = _zip_local.cache = {}
        _zip_local.pid = os.getpid()
    if path not in cache:
        cache[path] = zipfile.ZipFile(path)
    return cache[path]


@dataclass(frozen=True)
class SeqInfo:
    dataset: str
    split: str
    name: str
    fps: float
    length: int
    width: int
    height: int
    source: str  # folder path, or "zip::<zip path>::<prefix>"


@lru_cache(maxsize=None)
def _zip_index(zpath: str, prefix: str) -> dict[str, list[str]]:
    seqs: dict[str, list[str]] = {}
    for n in _zip(Path(zpath)).namelist():
        if n.startswith(prefix) and n.endswith(".jpg") and "/img1/" in n:
            seq = n[len(prefix):].split("/")[0]
            seqs.setdefault(seq, []).append(n)
    for v in seqs.values():
        v.sort()
    return seqs


def _parse_ini(text: str) -> configparser.SectionProxy:
    c = configparser.ConfigParser()
    c.read_string(text)
    return c["Sequence"]


def list_sequences(dataset: str, split: str) -> list[SeqInfo]:
    out: list[SeqInfo] = []
    if (dataset, split) in FOLDERS:
        root = FOLDERS[(dataset, split)]
        for d in sorted(p for p in root.iterdir() if (p / "gt" / "gt.txt").exists()):
            if dataset == "mot17" and not d.name.endswith("-FRCNN"):
                continue
            s = _parse_ini((d / "seqinfo.ini").read_text())
            name = d.name.replace("-FRCNN", "") if dataset == "mot17" else d.name
            out.append(SeqInfo(dataset, split, name, float(s["frameRate"]), int(s["seqLength"]),
                               int(s["imWidth"]), int(s["imHeight"]), str(d)))
    elif (dataset, split) in ZIPS:
        for zpath, prefix in ZIPS[(dataset, split)]:
            z = _zip(zpath)
            names = set(z.namelist())
            for n in sorted(names):
                if n.startswith(prefix) and n.endswith("/seqinfo.ini"):
                    seq = n[len(prefix):].split("/")[0]
                    if f"{prefix}{seq}/gt/gt.txt" not in names:
                        continue
                    s = _parse_ini(z.read(n).decode())
                    out.append(SeqInfo(dataset, split, seq, float(s["frameRate"]),
                                       int(s["seqLength"]), int(s["imWidth"]), int(s["imHeight"]),
                                       f"zip::{zpath}::{prefix}{seq}"))
    else:
        raise KeyError(f"no GT source for {dataset}/{split}")
    return out


def read_gt(seq: SeqInfo) -> np.ndarray:
    """(N, 9) float array: frame, id, x, y, w, h, conf, cls, vis. MOT17 keeps pedestrians (cls 1)
    with conf 1 only."""
    if seq.source.startswith("zip::"):
        _, zpath, inner = seq.source.split("::")
        text = _zip(Path(zpath)).read(f"{inner}/gt/gt.txt").decode()
    else:
        text = (Path(seq.source) / "gt" / "gt.txt").read_text()
    a = np.loadtxt(io.StringIO(text), delimiter=",", ndmin=2)
    if a.shape[1] < 9:
        a = np.pad(a, ((0, 0), (0, 9 - a.shape[1])), constant_values=1)
    if seq.dataset == "mot17":
        a = a[(a[:, 6] == 1) & (a[:, 7] == 1)]
    return a[np.lexsort((a[:, 0], a[:, 1]))]


def frame_bytes(seq: SeqInfo, frame: int) -> bytes:
    """Encoded JPEG bytes of a 1-based frame index."""
    if seq.source.startswith("zip::"):
        _, zpath, inner = seq.source.split("::")
        prefix = inner.rsplit("/", 1)[0] + "/"
        files = _zip_index(zpath, prefix)[inner.rsplit("/", 1)[1]]
        return _zip(Path(zpath)).read(files[frame - 1])
    d = Path(seq.source) / "img1"
    return (d / f"{frame:06d}.jpg").read_bytes() if (d / f"{frame:06d}.jpg").exists() \
        else (d / f"{frame:08d}.jpg").read_bytes()


def read_frame(seq: SeqInfo, frame: int, rgb: bool = True) -> np.ndarray:
    import cv2
    img = cv2.imdecode(np.frombuffer(frame_bytes(seq, frame), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if rgb else img
