# Biological foundation models

Two introductory notebooks:

1. [LoRA and ProtBERT](notebooks/01_lora_esm.ipynb): low-rank matrices, DoRA-like updates, and protein sequence tasks.
2. [Hyena and Evo 2](notebooks/02_hyena_evo2.ipynb): causal filters and promoter classification.

## Google Colab

| Notebook | Launch |
| --- | --- |
| LoRA and ProtBERT | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cactuskid/foundation-models-exercises/blob/main/notebooks/01_lora_esm.ipynb) |
| Hyena and Evo 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cactuskid/foundation-models-exercises/blob/main/notebooks/02_hyena_evo2.ipynb) |

These links open the version on `main`; upload your notebook to use local changes. Save a copy to Drive before editing.

1. Run the Miniforge bootstrap, rerun it after the automatic restart, then run the dependency cell. This setup follows [BioSystemsUM/GNNs](https://github.com/BioSystemsUM/GNNs).
2. Use CPU for the toy exercises. Select a GPU for ProtBERT.
3. The promoter classifier uses cached embeddings by default. To generate new embeddings, set `get_embeddings = True` in the Evo 2 setup cell and use an Ampere-or-newer GPU (e.g. A100 or L4, not T4), CUDA development tools, a C++ compiler, and sufficient GPU memory.

Colab runtimes and installed packages are temporary. Save results to Drive or download them. The Colab setup and full ProtBERT training have not been verified.

## Local installation

Run the setup cells to create a named Miniforge environment, select its kernel, and rerun setup. Alternatively, install [Miniforge](https://github.com/conda-forge/miniforge) and create a shared environment:

```bash
mamba env create -f environment.yml
mamba run -n foundation-models-course python -m ipykernel install --user --name foundation-models-course --display-name "Python (foundation-models-course)"
mamba run -n foundation-models-course jupyter lab
```

Select that environment's kernel and set `USE_EXISTING_ENV = True` in the notebook's setup cell. ProtBERT requires an internet connection for the first download and substantial memory; a GPU is recommended. For Evo 2, follow the [official setup](https://github.com/ArcInstitute/evo2#setup) in a separate environment, install `jupyterlab`, `datasets`, `pandas`, `scikit-learn`, and `matplotlib`, and use the existing-environment option.

## Data and results

- The [flavivirus CSV](data/flavivirus_export_2026-11-09.csv) comes from [DessimozLab/ESM3di](https://github.com/DessimozLab/ESM3di/blob/master/experiments/analyses/polyprotein_cut/dataset/Amarillovirales/flavivirus_export_2026-11-09.csv). Related sequences and shared accessions must be considered when interpreting train/test results.
- The promoter exercise uses the [revised Nucleotide Transformer benchmark](https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised). It defaults to sampled train/test splits and keeps the original chromosome-held-out split. Set both sample limits to `None` for the full dataset. Sampled metrics are not directly comparable to full-benchmark results.
- To reuse promoter embeddings without Evo 2, run the cache-load and classifier cells. If the file is missing, the notebook downloads it from GitHub.

Check dataset and model terms before reuse. The promoter benchmark does not specify a redistribution license.
