# DTD · Zero-shot CLIP and linear probing

Run the notebooks from the repository root with a Python environment containing PyTorch, datasets, transformers, scikit-learn, pandas, matplotlib, and Pillow.

- `exp1_2_zeroshot.ipynb` contains the team’s zero-shot baseline and prompt experiments. It generates feature and prompt-weight artifacts under `cache/`.
- `dtd_linear_probe.ipynb` runs Experiments 3–4 on validation and evaluates the full-data and 5-shot probes on test. Run it after the shared cache is available.
- `dtd_common.py` provides the shared data, CLIP and metric code. `splits/dtd_splits.json` records the ordered row indices used by both notebooks.

Generated caches, figures and run logs are local. Use the zero-shot notebook to regenerate the feature cache.
