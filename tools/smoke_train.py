"""Tiny training job to test slurm/train_template.sh end to end (GPU, checkpoint, resume).

    sbatch --gres=gpu:1g.20gb:1 --time=00:10:00 --job-name=smoke \
        slurm/train_template.sh python tools/smoke_train.py --epochs 3

Run it a second time with the same --job-name: the log must say "resumed from epoch 3"
and finish at once (training already done).
"""

import argparse
import time
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--ckpt-dir", required=True)
ap.add_argument("--resume", action="store_true")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)
model = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1)).to(
    dev
)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
ckpt = Path(a.ckpt_dir) / "last.pt"
start = 0
if a.resume and ckpt.exists():
    state = torch.load(ckpt, map_location=dev)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    start = state["epoch"]
    print(f"resumed from epoch {start}", flush=True)
if start >= a.epochs:
    print("training already finished", flush=True)
    raise SystemExit(0)

x = torch.randn(4096, 64, device=dev)
y = x[:, :1] * 2 + 0.1 * torch.randn(4096, 1, device=dev)
for ep in range(start, a.epochs):
    for _ in range(200):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss = torch.nn.functional.mse_loss(model(x).float(), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1}, ckpt)
    print(f"epoch {ep + 1}/{a.epochs} loss {loss.item():.4f} -> saved {ckpt}", flush=True)
    time.sleep(2)
if dev == "cuda":
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MB", flush=True)
print("OK", flush=True)
