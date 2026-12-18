.PHONY: install lint format test mocks etl baselines ts-train ts-report ts-plots baku-sim demo dashboard gpu-check disk
# On the server: anything heavier than mocks/tests -> sbatch slurm/cpu_template.sh make <target>

install:
	bash tools/setup_env.sh
	pre-commit install

lint:
	ruff check . && black --check .

format:
	ruff check --fix . && black .

test:
	pytest

mocks:
	python -m data_etl.mocks --out data/mock

etl:
	python -m data_etl.benchmarks --dataset metr-la  --h5 data/raw/metr-la.h5
	python -m data_etl.benchmarks --dataset pems-bay --h5 data/raw/pems-bay.h5

baselines:
	python -m baselines.run_baselines --dataset metr-la  --mlflow
	python -m baselines.run_baselines --dataset pems-bay --mlflow

DATASET ?= metr-la
ts-train:   # Part 3: all four models, then the comparison table (one GPU job: sbatch ... slurm/train_template.sh make ts-train)
	for m in lstm gru transformer patchtst; do \
		python -m ts.train --dataset $(DATASET) --model $$m --resume --mlflow || exit 1; \
	done
	python -m ts.report --dataset $(DATASET)

ts-report:
	python -m ts.report --dataset $(DATASET)

ts-plots:   # figures, error analysis and the file with Part 4 column names
	python -m ts.plots --dataset $(DATASET)
	python -m ts.export --dataset $(DATASET)

baku-sim:
	python -m baku_sim.generate --net sim/baku.net.xml --days 60 --jobs 8 --out data/baku_sim_raw
	python -m baku_sim.convert --raw data/baku_sim_raw

demo:
	python -m pipeline.run_demo --config configs/demo.yaml --serve

dashboard:
	streamlit run dashboard/app.py -- --run outputs/demo

gpu-check:
	bash slurm/debug_gpu_check.sh

disk:
	bash tools/disk_report.sh
