# ChronoTRACE

This repository contains the release code for **ChronoTRACE: Prefix-Based EEG-to-Image Retrieval with Visual Layer Bank**.

ChronoTRACE trains EEG-to-image retrieval models by preserving multiple nested EEG prefixes with one shared temporal encoder and aligning them to a fused visual target built from multiple frozen CLIP visual layers. The default configuration follows the paper setting on THINGS-EEG: 17 posterior/parietal/occipital channels, eight EEG prefix endpoints, eight CLIP ViT-B/32 visual layers, mean fusion on both branches, and a final-checkpoint evaluation protocol.

## Main Results

| Setting | Trainable params | Top-1 (%) | Top-5 (%) |
| --- | ---: | ---: | ---: |
| Final-state EEG readout | 12.50M | 76.65 | 95.15 |
| ChronoTRACE | 12.50M | 78.80 | 96.55 |
| Deepest CLIP layer | 10.66M | 32.60 | 66.65 |
| Deepest CLIP layer repeated 8 times | 12.50M | 33.10 | 67.85 |
| Eight distinct CLIP layers | 12.50M | 78.80 | 96.55 |

The paired Top-1 gain of prefix fusion over the final-state readout is 2.15 percentage points across ten subjects (paired t-test p = 0.000461). The source CSV/JSON files used for paper tables and statistics are in `paper/source_data/`.

## Installation

Create an environment with Python 3.12 and install the dependencies:

```bash
pip install -r requirements.txt
```

Or use the Conda environment file:

```bash
conda env create -f environment.yml
conda activate chronotrace
```

The pinned PyTorch wheels target CUDA 12.6. For a different CUDA or CPU-only setup, install the matching PyTorch build from the official PyTorch index, then install the remaining packages.

## Data Preparation

Download THINGS-EEG from its official source and arrange the preprocessed EEG arrays as:

```text
data/things_eeg/preprocessed_eeg_npy/
  info.json
  sub-01/train.npy
  sub-01/test.npy
  ...
  sub-10/train.npy
  sub-10/test.npy
```

The expected EEG array shape is `(objects, images, repeats, channels, time)`. ChronoTRACE averages repeats after selecting the 17 channels used in the paper:

```text
P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2
```

Prepare the THINGS image folders as:

```text
data/things_eeg/image_set/
  train_images/
  test_images/
```

Then extract the CLIP ViT-B/32 visual-layer bank:

```bash
python scripts/extract_visual_layer_bank.py \
  --image-set-dir data/things_eeg/image_set \
  --output-dir data/things_eeg/image_feature/ViT-B32-depth-bank-8 \
  --layers 1 2 4 5 7 8 10 12
```

This creates `level-100` through `level-107`, each containing `image_train.npy` and `image_test.npy`.

## Training

Train one subject with the paper default:

```bash
python scripts/train_intra_subject.py \
  --config configs/main.json \
  --subject sub-01 \
  --eeg-data-dir data/things_eeg/preprocessed_eeg_npy \
  --visual-bank-root data/things_eeg/image_feature/ViT-B32-depth-bank-8 \
  --output-dir results/chronotrace_main
```

Run all ten subjects on Windows PowerShell:

```powershell
.\scripts\run_main_experiment.ps1
```

The default paper settings are:

| Item | Value |
| --- | --- |
| EEG prefix endpoints | 25, 50, 75, 100, 125, 150, 200, 250 samples |
| Sampling rate interpretation | 100, 200, 300, 400, 500, 600, 800, 1000 ms at 250 Hz |
| EEG encoder | shared causal additive encoder |
| Hidden dimension | 1024 |
| Embedding dimension | 512 |
| Visual layers | CLIP ViT-B/32 blocks 1, 2, 4, 5, 7, 8, 10, 12 |
| Optimizer | AdamW, lr 1e-4, weight decay 1e-4 |
| Scheduler | cosine, minimum lr 1e-6 |
| Batch size / epochs | 1024 / 50 |
| Temperature | 0.07 |
| Checkpoint protocol | final epoch |

## Ablations

Final-state EEG readout:

```bash
python scripts/train_intra_subject.py \
  --config configs/final_state_control.json \
  --subject sub-01 \
  --eeg-data-dir data/things_eeg/preprocessed_eeg_npy \
  --visual-bank-root data/things_eeg/image_feature/ViT-B32-depth-bank-8 \
  --output-dir results/chronotrace_final_state_control
```

Visual-target controls:

```bash
python scripts/train_intra_subject.py \
  --config configs/visual_deepest.json \
  --subject sub-01 \
  --eeg-data-dir data/things_eeg/preprocessed_eeg_npy \
  --visual-bank-root data/things_eeg/image_feature/ViT-B32-depth-bank-8 \
  --output-dir results/chronotrace_visual_deepest

python scripts/train_intra_subject.py \
  --config configs/visual_deepest_repeat8.json \
  --subject sub-01 \
  --eeg-data-dir data/things_eeg/preprocessed_eeg_npy \
  --visual-bank-root data/things_eeg/image_feature/ViT-B32-depth-bank-8 \
  --output-dir results/chronotrace_visual_deepest_repeat8
```

Or use:

```powershell
.\scripts\run_ablation.ps1 -Variant final_state
.\scripts\run_ablation.ps1 -Variant visual_deepest
.\scripts\run_ablation.ps1 -Variant visual_deepest_repeat8
```

## Outputs

Each run writes:

```text
results/<experiment>/<subject>/<run_name>/seed-<seed>/
  config.json
  history.csv
  final_metrics.json
  final_embeddings.npz
  final_checkpoint.pt
```

`final_metrics.json` contains Top-1, Top-5, parameter count, train time, and diagnostic best-validation-by-test-epoch values. Paper numbers use the final checkpoint, not the best diagnostic epoch.

## Tests

Run the lightweight structural checks:

```bash
python tests/test_prefix_encoder.py
```

The tests verify output shapes, prefix-only causality, final-state fusion behavior, and the paper parameter count of 12,499,521 trainable parameters.

## Notes

The repository does not include THINGS-EEG data, extracted visual features, checkpoints, or logs. These files are excluded by `.gitignore` because they are large or controlled by the dataset license.

## Citation

```bibtex
@misc{wang2026chronotrace,
  title = {ChronoTRACE: Prefix-Based EEG-to-Image Retrieval with Visual Layer Bank},
  author = {Wang, Zhongshi and Wang, Zhifei and Chen, Xiaobing and Tian, Lixia},
  year = {2026},
  note = {Manuscript}
}
```
