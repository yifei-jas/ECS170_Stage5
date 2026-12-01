# ECS 170 Stage 5: GCN node classification

This implementation extends the course dataset and method base classes with a
two-layer graph convolutional network, using symmetric normalized adjacency,
row-normalized features, 16 hidden units, dropout 0.5 and Adam at 0.01.

## Data

Download the instructor archive from
https://drive.google.com/file/d/1L_MolRhZczh8eECQuTzABMXlVkyxl-yJ/view
and extract so `stage_5_data/cora/node` and `link` exist, with analogous
`citeseer` and `pubmed` folders. Node rows contain an ID, features, and label.

The course loader was adapted from the supplied loader by Jiawei Zhang:
https://drive.google.com/file/d/1Lfgnj6JtIab2dbbkw9E-EoXmcRp1kU5o/view

## Run

Install the packages in `requirements_stage5.txt`. The recorded environment used
Python 3.14.8 and PyTorch 2.14.1+cu126 on an RTX 3060 Laptop GPU.

```sh
python script/stage_5_script/script_experiments.py
python script/stage_5_script/script_experiments.py --output result/stage_5_result/hidden32 --protocols course --seeds 0 1 2 --hidden 32
```

The first command runs seeds 0-9 for each dataset under both protocols. The
course protocol uses 20 training nodes per class and class-balanced tests of
1,050 Cora, 1,200 Citeseer, and 600 Pubmed nodes. The paper-style protocol uses
the same training count and a uniformly sampled 1,000-node test. Both use 500
validation nodes. Splits are disjoint and saved in the run records. Features
and graph structure from the full graph participate in transductive propagation.

Training uses at most 200 epochs with a patience of 10 epochs, restoring the
checkpoint with minimum validation cross-entropy. L2 regularization applies
only to the first layer. The authors' TensorFlow code used a different
rolling-average stopping rule. The course Citeseer graph has 3,312 nodes,
compared with 3,327 in the paper. These are documented protocol differences.

## Results

All accuracies below are mean +/- standard error across 10 splits, in percent.

| Dataset | Course | Paper-style | Paper random splits |
|---|---|---|---|
| Citeseer | 66.06 +/- 0.50 | 69.01 +/- 0.32 | 67.9 +/- 0.5 |
| Cora | 80.77 +/- 0.66 | 79.24 +/- 0.47 | 80.1 +/- 0.5 |
| Pubmed | 79.23 +/- 1.00 | 78.08 +/- 0.78 | 78.9 +/- 0.7 |

Reference: Kipf and Welling, ICLR 2017, Table 2, https://arxiv.org/abs/1609.02907

## Verify recorded predictions

```sh
python script/stage_5_script/script_verify_results.py result/stage_5_result/comparison
python script/stage_5_script/script_verify_results.py result/stage_5_result/hidden32
```

The source package retains all 69 model checkpoints. Within each run directory,
`records.json` consolidates split indices, epoch histories, and test predictions
under dataset/protocol/seed keys. `all_results.json` contains per-run metrics,
`summary.json` and `summary.csv` contain aggregate scores, and
`data_sha256.json` records the input file hashes. Verification reloads each
checkpoint, reconstructs splits, and compares every prediction. CPU/GPU and
library differences can affect floating-point reproducibility.
