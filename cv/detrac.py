"""UA-DETRAC -> YOLO detection dataset + MOT ground truth for tracking evaluation.

UA-DETRAC: 100 sequences (60 train / 40 test) of 960x540 traffic video at 25 fps from 24 places in
Beijing and Tianjin, ~1.2 M boxes in 4 classes: car, bus, van, others. Put the extracted archives
anywhere under one folder; the converter searches it for

    MVI_xxxxx/img00001.jpg ...              (DETRAC-train-data / DETRAC-test-data, Insight-MVT_Annotation_*)
    MVI_xxxxx.xml or MVI_xxxxx_v3.xml       (DETRAC-Train-Annotations-XML / DETRAC-Test-Annotations-XML)

and tells train from test by the folder names. Then (a CPU job, never the notebook):

    python -m cv.detrac prepare --root $TEAM9_DATA/raw/ua-detrac --out $TEAM9_DATA/detrac_yolo --jobs 8
    python -m cv.detrac video --seq-dir $TEAM9_DATA/raw/ua-detrac/.../MVI_40701 --out data/videos/cam01.mp4

Choices (see cv/README.md):
* val = 10 of the 60 train **sequences** (every 6th), never random frames: neighbouring frames are
  near-duplicates, so a frame-level split would leak and inflate val mAP.
* consecutive frames are near-duplicates -> keep every ``--train-stride`` (5) frame for training,
  every ``--eval-stride`` (10) for val/test detection metrics. Tracking eval uses all frames.
* "ignored regions" (unlabelled vehicles: parking lots, far away) are painted grey in the images,
  so the detector is not punished for finding real but unlabelled cars.
"""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("car", "bus", "van", "others")
CLS_ID = {c: i for i, c in enumerate(CLASSES)}
SEQ_RE = re.compile(r"^(MVI_\d+)")
GREY = (114, 114, 114)


# ------------------------------------------------------------------ parsing
def parse_xml(xml_path: Path) -> dict:
    """-> {"frames": {num: [(id, x, y, w, h, cls), ...]}, "ignore": [(x, y, w, h)], "attrs": {...}}."""
    root = ET.parse(xml_path).getroot()
    ign = root.find("ignored_region")
    ignore = (
        [
            tuple(float(b.get(k)) for k in ("left", "top", "width", "height"))
            for b in ign.iter("box")
        ]
        if ign is not None
        else []
    )
    frames = {}
    for fr in root.iter("frame"):
        num = int(fr.get("num"))
        objs = []
        for tg in fr.iter("target"):
            b, at = tg.find("box"), tg.find("attribute")
            cls = (at.get("vehicle_type") if at is not None else "others") or "others"
            objs.append(
                (int(tg.get("id")), *(float(b.get(k)) for k in ("left", "top", "width", "height")),
                 cls if cls in CLS_ID else "others")
            )  # fmt: skip
        frames[num] = objs
    attrs = dict(root.find("sequence_attribute").attrib) if root.find("sequence_attribute") is not None else {}  # fmt: skip
    return {"frames": frames, "ignore": ignore, "attrs": attrs}


def _subset(rel: Path) -> str | None:
    """'train' / 'test' from folder names below the dataset root (never from the absolute path)."""
    for part in rel.parts[:-1]:
        p = part.lower()
        if "train" in p:
            return "train"
        if "test" in p:
            return "test"
    return None


ZENODO_LABELS = "zenodo-labels"  # YOLO txt labels from the Zenodo mirror, see unpack_zenodo


def find_sequences(root: Path) -> dict[str, dict]:
    """{seq: {"img_dir", "xml", "subset": train|test}} for every sequence that has frames and
    annotations. "xml" is the official XML file or, if there is none, the folder of the Zenodo
    mirror's YOLO txt labels (no track ids and no ignored regions: detection training only)."""
    xmls = {}
    for p in root.rglob("*.xml"):
        m = SEQ_RE.match(p.stem)
        if m:
            xmls[m.group(1)] = p
    seqs = {}
    for d in root.rglob("MVI_*"):
        if not (d.is_dir() and SEQ_RE.match(d.name)) or ZENODO_LABELS in d.parts:
            continue
        ann = xmls.get(d.name)
        if ann is None:
            yolo = [p for p in root.glob(f"{ZENODO_LABELS}/*/{d.name}") if p.is_dir()]
            ann = yolo[0] if yolo else None
        if ann is not None and any(d.glob("img*.jpg")):
            subset = _subset(d.relative_to(root)) or _subset(ann.relative_to(root)) or "train"
            seqs[d.name] = {"img_dir": d, "xml": ann, "subset": subset}
    return dict(sorted(seqs.items()))


def unpack_zenodo(zip_path: Path, root: Path) -> dict:
    """Zenodo record 14030107 (UA-DETRAC.zip: images/{train,val}/MVI_x__img00001.jpg + YOLO labels,
    val = the 40 official test sequences) -> the official layout this module reads:
    root/DETRAC-{train,test}-data/MVI_x/img00001.jpg and root/zenodo-labels/{train,test}/MVI_x/*.txt.
    """
    import zipfile

    n = Counter()
    pat = re.compile(r"(images|labels)/(train|val)/(MVI_\d+)__(img\d+\.(?:jpg|txt))$")
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            m = pat.search(info.filename)
            if not m:
                continue
            kind, sub, seq, fname = m.groups()
            sub = "train" if sub == "train" else "test"
            d = (
                root
                / (f"DETRAC-{sub}-data" if kind == "images" else f"{ZENODO_LABELS}/{sub}")
                / seq
            )
            dst = d / fname
            if not dst.exists():
                d.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(info))
            n[f"{kind}/{sub}"] += 1
    print(f"[detrac] unpacked {dict(n)} -> {root}")
    return dict(n)


def _read_yolo_dir(lbl_dir: Path, img_dir: Path) -> dict:
    """Zenodo YOLO labels -> the parse_xml structure (pixel boxes, no ids, no ignored regions)."""
    W, H = 960, 540
    first = next(iter(sorted(img_dir.glob("img*.jpg"))), None)
    if first is not None:
        H, W = cv2.imread(str(first)).shape[:2]
    frames = {}
    for img in sorted(img_dir.glob("img*.jpg")):
        num = int(img.stem[3:])
        objs = []
        lf = lbl_dir / f"{img.stem}.txt"
        if lf.exists():
            for line in lf.read_text().split("\n"):
                p = line.split()
                if len(p) == 5 and int(p[0]) < len(CLASSES):
                    c, cx, cy, w, h = int(p[0]), *map(float, p[1:])
                    objs.append((-1, (cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H, CLASSES[c]))
        frames[num] = objs
    return {"frames": frames, "ignore": [], "attrs": {"labels": "zenodo-yolo"}}


def split_sequences(seqs: dict, n_val: int) -> dict[str, str]:
    train = [s for s, v in seqs.items() if v["subset"] == "train"]
    step = max(1, len(train) // max(n_val, 1))
    val = set(train[::step][:n_val]) if n_val else set()
    return {
        s: ("test" if v["subset"] == "test" else "val" if s in val else "train")
        for s, v in seqs.items()
    }


# ------------------------------------------------------------------ conversion
def _convert_one(args) -> dict:
    seq, img_dir, xml, split, stride, out = args
    img_dir, out = Path(img_dir), Path(out)
    yolo = Path(xml).is_dir()
    ann = _read_yolo_dir(Path(xml), img_dir) if yolo else parse_xml(Path(xml))
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    n_img, cls_count = 0, Counter()
    for num in sorted(ann["frames"]):
        if (num - 1) % stride:
            continue
        src = img_dir / f"img{num:05d}.jpg"
        img = cv2.imread(str(src))
        if img is None:
            continue
        H, W = img.shape[:2]
        for x, y, w, h in ann["ignore"]:
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), GREY, -1)
        name = f"{seq}_img{num:05d}"
        cv2.imwrite(
            str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
        lines = []
        for _, x, y, w, h, cls in ann["frames"][num]:
            x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            lines.append(f"{CLS_ID[cls]} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                         f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")  # fmt: skip
            cls_count[cls] += 1
        (out / "labels" / split / f"{name}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else "")
        )
        n_img += 1

    if split in ("val", "test") and not yolo:  # MOT ground truth (needs track ids from the XML)
        mot = out / "mot" / split
        mot.mkdir(parents=True, exist_ok=True)
        rows = [f"{num},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,{CLS_ID[c]},1"
                for num in sorted(ann["frames"]) for tid, x, y, w, h, c in ann["frames"][num]]  # fmt: skip
        (mot / f"{seq}.txt").write_text("\n".join(rows) + "\n")
        (mot / f"{seq}.json").write_text(json.dumps({"img_dir": str(img_dir), "ignore": ann["ignore"],
                                                     "n_frames": len(ann["frames"]), "attrs": ann["attrs"]}))  # fmt: skip
    return {
        "seq": seq,
        "split": split,
        "images": n_img,
        "classes": dict(cls_count),
        "attrs": ann["attrs"],
    }


def prepare(
    root: Path, out: Path, n_val=10, train_stride=5, eval_stride=10, jobs=4, limit=None
) -> dict:
    seqs = find_sequences(root)
    if not seqs:
        raise FileNotFoundError(
            f"no UA-DETRAC sequences (MVI_xxxxx folder + MVI_xxxxx.xml) under {root}"
        )
    if limit:  # smoke test: a few sequences per subset
        keep = [s for s in seqs if seqs[s]["subset"] == "train"][:limit] + \
               [s for s in seqs if seqs[s]["subset"] == "test"][: max(1, limit // 3)]  # fmt: skip
        seqs = {s: seqs[s] for s in keep}
        n_val = min(n_val, max(1, limit // 3))
    split = split_sequences(seqs, n_val)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(s, str(v["img_dir"]), str(v["xml"]), split[s], train_stride if split[s] == "train" else eval_stride,
              str(out)) for s, v in seqs.items()]  # fmt: skip
    print(
        f"[detrac] {len(tasks)} sequences: "
        + ", ".join(f"{k}={v}" for k, v in Counter(split.values()).items())
    )
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            res = list(ex.map(_convert_one, tasks))
    else:
        res = [_convert_one(t) for t in tasks]

    names = {i: c for i, c in enumerate(CLASSES)}
    data = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }
    if any(r["split"] == "test" for r in res):
        data["test"] = "images/test"
    import yaml

    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    stats = {
        "splits": {},
        "sequences": res,
        "train_stride": train_stride,
        "eval_stride": eval_stride,
    }
    for sp in ("train", "val", "test"):
        rs = [r for r in res if r["split"] == sp]
        cc = Counter()
        for r in rs:
            cc.update(r["classes"])
        stats["splits"][sp] = {
            "sequences": len(rs),
            "images": sum(r["images"] for r in rs),
            "boxes": dict(cc),
        }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    for sp, s in stats["splits"].items():
        print(f"[detrac] {sp:<5} {s['sequences']:3d} seq  {s['images']:6d} images  {s['boxes']}")
    print(f"[detrac] -> {out / 'data.yaml'}")
    return stats


def seq_to_video(seq_dir: Path, out: Path, fps=25.0, max_frames=None) -> Path:
    files = sorted(seq_dir.glob("img*.jpg"))[:max_frames]
    if not files:
        raise FileNotFoundError(seq_dir)
    h, w = cv2.imread(str(files[0])).shape[:2]
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in files:
        vw.write(cv2.imread(str(f)))
    vw.release()
    print(f"[detrac] {len(files)} frames ({len(files) / fps:.0f} s) -> {out}")
    return out


def load_mot(path: Path) -> np.ndarray:
    """MOT txt -> float array [K, 9]: frame, id, x, y, w, h, conf, cls, vis."""
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    return a if a.size else np.zeros((0, 9))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    zp = sub.add_parser("unpack-zenodo", help="Zenodo UA-DETRAC.zip -> official folder layout")
    zp.add_argument("--zip", required=True, type=Path)
    zp.add_argument("--root", required=True, type=Path)
    p = sub.add_parser("prepare", help="UA-DETRAC -> YOLO dataset + MOT ground truth")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--val-seqs", type=int, default=10)
    p.add_argument("--train-stride", type=int, default=5)
    p.add_argument("--eval-stride", type=int, default=10)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="only N train sequences (smoke test)")
    v = sub.add_parser("video", help="sequence folder -> mp4 (demo input for cv.infer)")
    v.add_argument("--seq-dir", required=True, type=Path)
    v.add_argument("--out", required=True, type=Path)
    v.add_argument("--fps", type=float, default=25.0)
    v.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "unpack-zenodo":
        unpack_zenodo(a.zip, a.root)
    elif a.cmd == "prepare":
        prepare(a.root, a.out, a.val_seqs, a.train_stride, a.eval_stride, a.jobs, a.limit)
    else:
        seq_to_video(a.seq_dir, a.out, a.fps, a.max_frames)


if __name__ == "__main__":
    main()
