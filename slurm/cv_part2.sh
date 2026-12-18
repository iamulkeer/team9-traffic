#!/bin/bash
# Part 2 (computer vision) on the GPU server, one step at a time. Run from the repo root in the
# JupyterLab terminal with the team venv active:
#
#   bash slurm/cv_part2.sh setup          # once: packages, YOLO26 weights, plot font
#   bash slurm/cv_part2.sh download       # UA-DETRAC -> $TEAM/data/raw/ua-detrac (background, ~10 GB)
#   bash slurm/cv_part2.sh check-data     # what the download contains
#   bash slurm/cv_part2.sh prepare        # CPU job: XML -> YOLO labels + MOT ground truth
#   bash slurm/cv_part2.sh smoke          # debug slice, < 25 min: GPU memory + seconds per epoch
#   bash slurm/cv_part2.sh train-n        # fast slice  (book the sheet + tell the team first)
#   bash slurm/cv_part2.sh train-s        # fast slice, after train-n has finished
#   bash slurm/cv_part2.sh track-eval     # fast slice: {26n,26s} x {ByteTrack,BoT-SORT} on val
#   bash slurm/cv_part2.sh demo-video     # UA-DETRAC test sequence -> mp4 + grid snapshot to calibrate
#   bash slurm/cv_part2.sh status         # queue, latest logs, finished runs
#
# GPU steps ask for confirmation unless YES=1. Override times with TIME_N / TIME_S / TIME_EVAL.
set -euo pipefail

TEAM=${TEAM_ROOT:-/data/teams/team9}
RAW=$TEAM/data/raw/ua-detrac
YOLO=$TEAM/data/detrac_yolo
CKPT=$TEAM/checkpoints
OUT=$TEAM/outputs/cv
export TEAM9_DATA=${TEAM9_DATA:-$TEAM/data}   # configs read ${TEAM9_DATA}; sbatch --wrap jobs inherit it
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:$TEAM/mlruns}
mkdir -p logs

# Official UA-DETRAC Google Drive (sites.google.com/view/daweidu/projects/ua-detrac)
GD_IMAGES=1fQC6CEWOeL9pnJ4ZdD7U2gromcnWDRgm        # DETRAC-Images (one file)
GD_ANNOS=1am_x3ywLJnABq4REtzbi0XTu5csFrp8v         # DETRAC-Annos (a folder)
# Mirror if Drive refuses (quota): Zenodo record 14030107, annotation format not documented
ZENODO_URL="https://zenodo.org/records/14030107/files/UA-DETRAC.zip?download=1"
ZENODO_MD5=7c95672c6de412888df774b7a3d1e11f

confirm() {
    [[ "${YES:-0}" == 1 ]] && return 0
    echo "$1"
    read -r -p "Booked the GPU sheet and told the team? [y/N] " ans
    [[ "$ans" == y || "$ans" == Y ]] || { echo "cancelled"; exit 1; }
}

extract_all() {  # unzip / untar every archive under $1 once, next to itself
    find "$1" -type f \( -name '*.zip' -o -name '*.tar' -o -name '*.tar.gz' -o -name '*.tgz' \) |
        while read -r f; do
            [[ -f "$f.extracted" ]] && continue
            echo "extract $f"
            case "$f" in
                *.zip) unzip -q -o "$f" -d "$(dirname "$f")" ;;
                *) tar -xf "$f" -C "$(dirname "$f")" ;;
            esac
            touch "$f.extracted"
        done
}

check_data() {
    local seqs xmls
    seqs=$(find "$RAW" -type d -name 'MVI_*' 2>/dev/null | wc -l)
    xmls=$(find "$RAW" -type f -name 'MVI_*.xml' 2>/dev/null | wc -l)
    echo "UA-DETRAC in $RAW: $seqs MVI_* frame folders, $xmls MVI_*.xml annotation files"
    du -sh "$RAW" 2>/dev/null || true
    if (( seqs >= 100 && xmls >= 100 )); then
        echo "OK: complete (60 train + 40 test sequences expected). Next: bash slurm/cv_part2.sh prepare"
    else
        echo "INCOMPLETE: expected 100 sequences and 100 XML files. Top-level layout:"
        find "$RAW" -maxdepth 3 | head -40
    fi
}

step=${1:-help}
case "$step" in
setup)
    pip install -e ".[cv]" gdown
    python -c "import torch; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
    python -c "import cv2" 2>/dev/null || { pip uninstall -y opencv-python; pip install opencv-python-headless; }
    python -c "from ultralytics import YOLO; YOLO('yolo26n.pt'); YOLO('yolo26s.pt'); \
from ultralytics.utils.checks import check_font; check_font('Arial.ttf')"
    echo "If torch is not a cu128 build: bash tools/setup_env.sh (Part 1) to restore it."
    ;;
download)
    mkdir -p "$RAW"
    nohup bash -c "
        set -x
        cd '$RAW'
        if gdown --continue '$GD_IMAGES' && gdown --folder '$GD_ANNOS' -O annos; then
            echo DOWNLOAD_DONE_DRIVE
        else
            echo 'Google Drive failed (quota?) -> Zenodo mirror'
            wget -c -O UA-DETRAC.zip '$ZENODO_URL' &&
                echo '$ZENODO_MD5  UA-DETRAC.zip' | md5sum -c - && echo DOWNLOAD_DONE_ZENODO
        fi
    " > logs/cv_download.log 2>&1 &
    echo "download running in the background (pid $!), log: logs/cv_download.log"
    echo "when it has finished: bash slurm/cv_part2.sh check-data"
    ;;
check-data)
    [[ -d "$RAW" ]] || { echo "$RAW does not exist yet: run the download step first"; exit 1; }
    extract_all "$RAW"
    check_data
    ;;
prepare)
    sbatch --job-name=cv_detrac slurm/cpu_template.sh \
        python -m cv.detrac prepare --root "$RAW" --out "$YOLO" --jobs 8
    echo "then: cat $YOLO/stats.json"
    ;;
smoke)
    sbatch --job-name=cv_smoke --gres=gpu:1g.20gb:1 --time=00:25:00 --cpus-per-task=8 --mem=32G \
        --output=logs/%x-%j.out --wrap "python -m cv.train --config configs/cv_yolo26n.yaml \
        --epochs 2 --fraction 0.05 --ckpt-dir $CKPT/cv_smoke --no-eval"
    echo "log: logs/cv_smoke-<job>.out (look for GPU_mem and the epoch time)"
    ;;
train-n | train-s)
    m=${step#train-}
    t=$([[ $m == n ]] && echo "${TIME_N:-04:00:00}" || echo "${TIME_S:-07:00:00}")
    confirm "Submitting cv_yolo26$m on the fast slice for $t."
    sbatch --job-name="cv_yolo26$m" --time="$t" --cpus-per-task=8 --mem=32G \
        slurm/train_template.sh python -m cv.train --config "configs/cv_yolo26$m.yaml"
    ;;
track-eval)
    confirm "Submitting the tracking evaluation on the fast slice for ${TIME_EVAL:-02:00:00}."
    sbatch --job-name=cv_track_eval --gres=gpu:2g.20gb:1 --time="${TIME_EVAL:-02:00:00}" \
        --cpus-per-task=8 --mem=32G --output=logs/%x-%j.out --wrap "python -m cv.eval_tracking \
        --mot $YOLO/mot/val --weights $CKPT/cv_yolo26n/best.pt $CKPT/cv_yolo26s/best.pt \
        --trackers bytetrack botsort --out $OUT/tracking"
    ;;
demo-video)
    seq=$(find "$RAW" -type d -name "${SEQ:-MVI_40701}" | head -1)
    [[ -n "$seq" ]] || { echo "sequence ${SEQ:-MVI_40701} not found under $RAW"; exit 1; }
    mkdir -p data/videos
    python -m cv.detrac video --seq-dir "$seq" --out data/videos/cam01.mp4
    python -m cv.calibrate snapshot --video data/videos/cam01.mp4 --out data/videos/cam01_grid.png
    echo "open data/videos/cam01_grid.png and read the 4 road corners for cv.calibrate make"
    ;;
status)
    squeue -u "$USER" -o "%.10i %.16j %.8T %.10M %.10l %R" || true
    for f in $(ls -t logs/cv_*.out 2>/dev/null | head -3); do echo "== $f"; tail -n 5 "$f"; done
    for d in "$CKPT"/cv_yolo26*; do
        [[ -d "$d" ]] || continue
        echo "== $d: $(ls "$d" | tr '\n' ' ')"
        [[ -f "$d/metrics.json" ]] && head -c 600 "$d/metrics.json" && echo
    done
    ;;
*)
    sed -n '2,17p' "$0"
    ;;
esac
