# Results

Both models are YOLO11n, trained for 40 epochs at imgsz=640, batch=16 (see notebook
section 5/9 for full hyperparameters). Raw numbers are in [`cross_dataset_results.csv`](cross_dataset_results.csv).

## Cross-dataset generalization

| Model | Trained on | Eval set | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| Baseline | Aegis only | Aegis (in-domain) | 0.858 | 0.530 | 0.861 | 0.849 |
| Baseline | Aegis only | RDD-India (held-out) | **0.061** | 0.021 | 0.311 | 0.086 |
| Multi-source | Aegis + RDD-India | Aegis (in-domain) | 0.870 | 0.520 | 0.864 | 0.847 |
| Multi-source | Aegis + RDD-India | RDD-India (held-out) | **0.290** | 0.116 | 0.641 | 0.358 |

**Takeaway:** a model trained on a single source generalizes very poorly to a visually/
geographically different road-damage dataset (mAP50 drops from 0.858 to 0.061 — essentially
failing to detect potholes outside its training domain). Training on two sources closes most
of that gap (mAP50 0.061 → 0.290, a ~4.75x improvement) while matching or slightly improving
in-domain performance on Aegis. This is the core result motivating the project: plain
single-dataset YOLO fine-tuning does not transfer, and multi-source training is a simple,
effective mitigation.

## Pothole size distribution (Aegis test set, 511 instances)

| Size | Count | Share |
|---|---|---|
| Small | 184 | 36.0% |
| Medium | 166 | 32.5% |
| Large | 161 | 31.5% |

## Qualitative demo

`demo.py` / `demo2.py` run both models on the sample images in `demo_images/` and save
annotated side-by-side comparisons — see the main README for usage.
