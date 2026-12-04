"""Train CSRNet on ShanghaiTech so dense zones can be counted from a density map.

    python -m crowdsense.vision.train_csrnet --data path/to/ShanghaiTech --part B

* ``--data`` is the folder that contains ``part_A`` / ``part_B`` (any names that start with
  ``part_A`` or ``part_B`` work, e.g. ``part_B_final``), each with ``train_data`` and ``test_data``,
  each with ``images/IMG_n.jpg`` and ``ground-truth/GT_IMG_n.mat``.
* Part B (busy streets, fixed cameras) is the right choice for CCTV; Part A is very dense internet
  photos. ``--part AB`` trains on both.
* The best model (lowest test error) is saved to ``models/csrnet.pth`` and picked up by the
  dashboard automatically; its scores go to ``models/csrnet_metrics.json``.

Ground truth: every head is a dot. Each dot is spread into a small Gaussian blob that sums to 1,
so the whole density map sums to the number of people. CSRNet learns to draw that map at 1/8 of
the image size. Part B uses a fixed blob size (sigma 15 px); Part A uses blobs sized by the distance
to the 3 nearest neighbours (people far away look smaller), as in the CSRNet paper.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.io import loadmat
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader, Dataset

from .csrnet import CSRNet

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "models" / "csrnet.pth"
CACHE = ROOT / "data" / "csrnet_cache"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
STRIDE = 8                          # CSRNet output is 1/8 of the input size


# ---------------------------------------------------------------- ground truth
def find_pairs(root, parts, split):
    """[(image path, ground-truth .mat path)] for the given parts ('A', 'B') and split."""
    pairs = []
    for img in sorted(Path(root).rglob("IMG_*.jpg")):
        names = [p.lower() for p in img.parts]
        if not any(n.startswith(f"part_{x.lower()}") for n in names for x in parts):
            continue
        if f"{split}_data" not in names:
            continue
        gt = img.parent.parent / "ground-truth" / f"GT_{img.stem}.mat"
        if gt.exists():
            pairs.append((img, gt))
    return pairs


def load_points(gt_path):
    info = loadmat(str(gt_path))["image_info"]
    return np.asarray(info[0, 0][0, 0][0], dtype=np.float64).reshape(-1, 2)


def _add_blob(d, x, y, sigma):
    r = int(3 * sigma) + 1
    h, w = d.shape
    xi, yi = int(round(min(max(x, 0), w - 1))), int(round(min(max(y, 0), h - 1)))
    x0, x1, y0, y1 = max(0, xi - r), min(w, xi + r + 1), max(0, yi - r), min(h, yi + r + 1)
    gx = np.exp(-0.5 * ((np.arange(x0, x1) - xi) / sigma) ** 2)
    gy = np.exp(-0.5 * ((np.arange(y0, y1) - yi) / sigma) ** 2)
    blob = np.outer(gy, gx)
    d[y0:y1, x0:x1] += blob / blob.sum()            # every head adds exactly 1, even at the border


def density_map(shape, points, adaptive):
    d = np.zeros(shape, np.float32)
    if len(points) == 0:
        return d
    if adaptive and len(points) > 3:
        dist, _ = cKDTree(points).query(points, k=4)
        sigmas = np.clip(0.3 * dist[:, 1:].mean(axis=1), 1.0, 30.0)
    else:
        sigmas = np.full(len(points), 15.0 if not adaptive else 4.0)
    for (x, y), s in zip(points, sigmas):
        _add_blob(d, x, y, s)
    return d


def downsample(d):
    """Sum 8x8 blocks: the count is kept exactly."""
    h, w = d.shape[0] // STRIDE, d.shape[1] // STRIDE
    return d[:h * STRIDE, :w * STRIDE].reshape(h, STRIDE, w, STRIDE).sum(axis=(1, 3))


def prepare(img_path, gt_path, adaptive, cache=None):
    """(normalised RGB image cropped to a multiple of 8, density map at 1/8). Cached as .npz."""
    cache = Path(cache or CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha1(f"{Path(gt_path).resolve()}|{Path(gt_path).stat().st_mtime}|{adaptive}".encode()).hexdigest()[:12]
    key = cache / f"{img_path.stem}_{tag}.npz"           # tied to this exact file: no mix-ups
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    h, w = (img.shape[0] // STRIDE) * STRIDE, (img.shape[1] // STRIDE) * STRIDE
    img = ((img[:h, :w].astype(np.float32) / 255.0) - MEAN) / STD
    if key.exists():
        return img, np.load(key)["d"]
    d = downsample(density_map(img.shape[:2], load_points(gt_path), adaptive))
    np.savez_compressed(key, d=d)
    return img, d


class CrowdSet(Dataset):
    def __init__(self, pairs, train, crop=256):
        self.items = [(p, g, "part_a" in str(p).lower()) for p, g in pairs]
        self.train, self.crop = train, crop

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, d = prepare(*self.items[i])
        if self.train:
            c = self.crop
            if img.shape[0] < c or img.shape[1] < c:          # small images: pad with zeros
                ph, pw = max(0, c - img.shape[0]), max(0, c - img.shape[1])
                img = np.pad(img, ((0, ph), (0, pw), (0, 0)))
                d = np.pad(d, ((0, ph // STRIDE + 1), (0, pw // STRIDE + 1)))[:img.shape[0] // STRIDE,
                                                                             :img.shape[1] // STRIDE]
            y = random.randrange(0, (img.shape[0] - c) // STRIDE + 1) * STRIDE
            x = random.randrange(0, (img.shape[1] - c) // STRIDE + 1) * STRIDE
            img = img[y:y + c, x:x + c]
            d = d[y // STRIDE:(y + c) // STRIDE, x // STRIDE:(x + c) // STRIDE]
            if random.random() < 0.5:
                img, d = img[:, ::-1], d[:, ::-1]
        return (torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(d))[None])


# ---------------------------------------------------------------- training
def evaluate(model, loader, device):
    model.eval()
    errors = []
    with torch.no_grad():
        for img, d in loader:
            pred = model(img.to(device)).float().sum().item()
            errors.append(pred - d.sum().item())
    e = np.array(errors)
    return {"mae": round(float(np.abs(e).mean()), 2), "rmse": round(float(np.sqrt((e ** 2).mean())), 2)}


def train(data, part="B", epochs=200, batch=8, lr=1e-5, crop=256, workers=2, vgg=True, limit=None,
          out=OUT, eval_every=5, seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    parts = list(part.upper())
    train_pairs, test_pairs = find_pairs(data, parts, "train"), find_pairs(data, parts, "test")
    if limit:
        train_pairs, test_pairs = train_pairs[:limit], test_pairs[:limit]
    if not train_pairs or not test_pairs:
        raise SystemExit(f"No ShanghaiTech part {part} images found under {data}. "
                         "Point --data at the folder that contains part_A / part_B.")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Training CSRNet on part {part}: {len(train_pairs)} train / {len(test_pairs)} test images, "
          f"device {device}")
    if device == "cpu":
        print("No GPU found: this works but is very slow. Use Google Colab (free GPU) for real training.")
    print("Preparing density maps (first run only)...")
    for p, g in train_pairs + test_pairs:
        prepare(p, g, "part_a" in str(p).lower())

    model = (CSRNet.with_vgg_frontend() if vgg else CSRNet()).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_loader = DataLoader(CrowdSet(train_pairs, True, crop), batch_size=batch, shuffle=True,
                              num_workers=workers, drop_last=len(train_pairs) > batch)
    test_loader = DataLoader(CrowdSet(test_pairs, False), batch_size=1, num_workers=workers)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, history = None, []
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for img, d in train_loader:
            img, d = img.to(device), d.to(device)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                pred = model(img)
            loss = ((pred.float() - d) ** 2).sum() / img.shape[0]
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        line = f"epoch {epoch:3d}/{epochs}  loss {total / len(train_loader):.4f}  {time.time() - t0:.0f}s"
        if epoch % eval_every == 0 or epoch == epochs:
            m = evaluate(model, test_loader, device)
            history.append({"epoch": epoch, **m})
            line += f"  test MAE {m['mae']}  RMSE {m['rmse']}"
            if best is None or m["mae"] < best["mae"]:
                best = {"epoch": epoch, **m}
                torch.save(model.state_dict(), out)
                line += "  (saved best)"
        print(line, flush=True)
    metrics = {"part": part, "train_images": len(train_pairs), "test_images": len(test_pairs),
               "best": best, "history": history}
    out.with_name("csrnet_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Best test MAE {best['mae']} people per image at epoch {best['epoch']}. Saved {out}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="folder that contains part_A / part_B")
    ap.add_argument("--part", default="B", choices=["A", "B", "AB"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--limit", type=int, help="use only N images (quick test)")
    ap.add_argument("--no-vgg", action="store_true", help="skip the ImageNet VGG-16 start (much worse)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    train(a.data, a.part, a.epochs, a.batch, a.lr, a.crop, a.workers, not a.no_vgg, a.limit, a.out, a.eval_every)
