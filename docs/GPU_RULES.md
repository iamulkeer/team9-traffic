# GPU rules (team9)

Server facts are in [`CLUSTER.md`](CLUSTER.md). Team budget: **145 h** of fast-slice time.
Our split: Part 1 — 8 h, Part 2 — 34 h, Part 3 — 30 h, Part 4 — 40 h, Part 5 — 12 h (reserve 21 h).

1. **One fast-slice job for the whole team at a time.** Book a row in the shared Google Sheet
   (template: `docs/gpu_booking_sheet.csv`) and write in the team chat **before** `sbatch`.
   A second job of ours only waits (`AssocGrpGRES`) and blocks the queue.
2. **Realistic `--time`** (≤ 08:00:00). A job starts only if the remaining budget covers its
   `--time`; we are charged only for the real run time.
3. **Debug slice (`1g.20gb`) for smoke tests only**, < 30 min (5 epochs / 1000 steps).
4. **Always checkpoint** (`--ckpt-dir`, `last.pt` every epoch). `slurm/train_template.sh` resubmits
   itself before the time limit (`MAX_RESUBMITS`, default 2) and resumes from `last.pt`.
5. **≤ 8 jobs in the queue** for the team (running + waiting). No job arrays of 20 seeds.
6. **No GPU work in the notebook** (it cannot see the GPU, has 1 CPU / 6 GB). Heavy CPU work —
   `slurm/cpu_template.sh`.
7. **One torch for everyone** (cu128, installed once by Part 1). Never `pip install torch` yourself.
8. **Disk** (180 GB soft / 200 GB hard, no backup): keep only `best.pt` + `last.pt` per run,
   `bash tools/disk_report.sh` daily, `pip cache purge` after installs. Copy results off the server.
9. **Cancel** jobs you no longer need (`scancel`) and `exit` interactive `srun` shells.
10. **Never commit** the access file (VPN key, token). `.gitignore` and pre-commit guard this.
