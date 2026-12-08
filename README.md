# DTD · Zero-shot CLIP vs. supervised training

How well does CLIP recognize textures without DTD labels, and how much do supervised training and partial fine-tuning help? We use CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) on `tanganke/dtd`. The shared split contains 3,008 training, 752 validation, and 1,880 test images across 47 classes. We select configurations on validation and report final accuracy and macro-F1 on test.

## Run the notebooks

Run from the repository root in Jupyter or VS Code. Install PyTorch for your runtime, plus `datasets`, `transformers`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`, and `Pillow`. Experiments 1–4 can run on CPU. Experiment 5 requires CUDA.

1. [Experiments 1–2 · Zero-shot and prompts](exp1_2_zeroshot.ipynb) compares a single prompt, alternative wordings, and prompt ensembles. It writes normalized image features and zero-shot weights to `cache/`.
2. [Experiments 3–4 · Linear probe and label efficiency](dtd_linear_probe.ipynb) reuses the cache to train a full-data probe and compare 1, 5, 10, and 64 labeled images per class. The validation sweep uses three seeds for each few-shot condition.
3. [Experiment 5 · Partial fine-tuning](dtd_partial_fine_tuning.ipynb) initializes both classifier heads from the full-data probe. It compares head-only training with training the head and the final CLIP vision block, using the cache from Experiments 1–2 for initialization and earlier baselines.

[dtd_common.py](dtd_common.py) contains shared loading, CLIP encoding, metrics, and logging. [splits/dtd_splits.json](splits/dtd_splits.json) fixes the ordered row indices. The notebooks generate local files in `cache/`, `figures/`, and `results/`. Experiment 5 writes its checkpoints and predictions to `results/dtd_partial_ft/`.

## Test results

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Zero-shot, single prompt | 42.23% | 0.3727 |
| Zero-shot, prompt ensemble | 43.99% | 0.3904 |
| 5-shot linear probe, mean over three seeds (Experiment 4) | 51.10% | 0.4813 |
| Full-data linear probe | 68.40% | 0.6779 |
| Frozen CLIP, GPU-trained head (Experiment 5 control) | 69.52% | 0.6896 |
| Partial fine-tuning, head and final vision block | **77.98%** | **0.7785** |

Partial fine-tuning gained 8.46 percentage points over the head-only control. In Experiment 5, the measured GPU training steps took 59.54 s versus 49.66 s for the control. Training wall time was 180.99 s versus 176.11 s on an RTX 4060 Laptop GPU.
