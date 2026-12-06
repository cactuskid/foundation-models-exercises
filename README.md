# Biological foundation models: notebook sketches

Two introductory notebooks, intended as a starting point for a course:

1. [LoRA and ProtBERT](notebooks/01_lora_esm.ipynb): low-rank and DoRA-like matrix exercises, including an adapter-rank comparison, followed by a tiny protein-classification fine-tuning example. The filename is retained for existing links.
2. [Hyena and Evo 2](notebooks/02_hyena_evo2.ipynb): causal convolution and gating exercises, optional Evo 2 inference, and a CPU-only trained Hyena-style waveform denoiser.

The LoRA notebook also explores the local [flavivirus CSV](data/flavivirus_export_2026-11-09.csv): genus counts, protein-name frequencies, and sequence lengths. These cells require no model download and do not change the artificial classification task. The file was retrieved from [DessimozLab/ESM3di](https://github.com/DessimozLab/ESM3di/blob/master/experiments/analyses/polyprotein_cut/dataset/Amarillovirales/flavivirus_export_2026-11-09.csv); its upstream Git blob SHA is `2a5736fe9f554a143b1b4aee3b1f19458254efde`. The upstream repository uses MIT; consult its dataset provenance and applicable data terms before redistribution. Rows from shared accessions or related sequences should not be treated as independent examples for a future training split.

## Google Colab

| Notebook | Launch |
| --- | --- |
| LoRA, DoRA-like approximation, and ProtBERT | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cactuskid/foundation-models-exercises/blob/main/notebooks/01_lora_esm.ipynb) |
| Hyena, EEG, and optional Evo 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cactuskid/foundation-models-exercises/blob/main/notebooks/02_hyena_evo2.ipynb) |

These links open the notebooks published on `main` in [cactuskid/foundation-models-exercises](https://github.com/cactuskid/foundation-models-exercises). Local changes appear there only after publication. Choose **File → Save a copy in Drive** before editing. Alternatively, use **File → Upload notebook** for a local version.

The Colab environment setup follows [BioSystemsUM/GNNs](https://github.com/BioSystemsUM/GNNs): run the Miniforge bootstrap first, wait for its one-time automatic restart, rerun the bootstrap, then run the dependency cell. Miniforge is connected to Colab's managed Python runtime; there is no kernel to select in the web interface. Mamba installs numerical dependencies into `/usr/local`, preserving the active Python major/minor version and selecting a CUDA or CPU PyTorch build from NVIDIA driver availability. The dependency cell checks imports in a fresh process and verifies a CUDA allocation when a GPU is present.

Transformers/PEFT (LoRA notebook) and KaggleHub/Datasets (Hyena notebook) use pip in that same Miniforge environment. Outside Colab, both setup cells leave the selected environment unchanged; use the local installation below. This intentionally differs from the GNN repo's automatic local environment creation. The exploratory CSV cell downloads missing data in Colab and verifies the recorded Git blob SHA; EEG data are downloaded by KaggleHub. Evo 2 remains a separate optional GPU installation. If already imported packages change, restart and rerun both setup cells. Runtime deletion removes the environment, so recreate it in every new session and save results to Drive or download them.

For the synthetic boundary tutorial, select a GPU runtime, run both LoRA notebook setup cells (rerunning the bootstrap after its automatic restart), then run section 4 directly. It uses pretrained ProtBERT with query/value LoRA and a token-classification head, not a random substitute. The dataset contains only generated strings and an arbitrary repeated-neighbor boundary rule; it is independent of the real CSV. Special tokens, padding, and terminal residues are excluded from loss and metrics. The tutorial uses scikit-learn for held-out boundary precision/recall/F1 and accuracy, reports an all-negative baseline, and plots a ROC curve with AUC using positive-class probabilities. Do not run the earlier model section in the same runtime unless you have memory for two checkpoints.

The synthetic label alignment, training/inference interfaces, and LoRA gradients were smoke-tested locally with a tiny BERT test fixture and the official ProtBERT vocabulary. The notebook itself loads pretrained ProtBERT; its full training run and an actual Colab runtime have not been validated.

Run the introductory exercises on the default CPU runtime. For ProtBERT, select **Runtime → Change runtime type → GPU** before running the notebook. For optional Evo 2 inference, select an Ampere-or-newer GPU (such as A100 or L4, not T4), rerun the initial setup, and run the optional GPU setup cell. It checks for CUDA development tools and a C++ compiler, installs FlashAttention build prerequisites and the light 7B stack without Transformer Engine, preserves the active PyTorch version, and verifies imports in a fresh Python process. It does not install GPU drivers or download model weights. Enough GPU memory is still required; Colab hardware varies and the model may not fit on the GPU assigned. The toy Hyena exercise does not require this optional installation. Neither model section has been tested on Colab yet.

The waveform-denoising section is independent of Evo 2: run the initial setup, then that section's cells directly on CPU. It trains four shared causal filters with learned input/output gates on noisy sums of sine waves, using clean sums as targets. It reports test MSE/RMSE against the unchanged noisy-input baseline on independently generated examples and plots the learned filters and reconstructions. This simplified synthetic experiment is not a full Hyena implementation.

The following optional EEG experiment downloads [Complete EEG dataset](https://www.kaggle.com/datasets/amananandrai/complete-eeg-dataset) with KaggleHub (internet required; the dataset is cached locally). Run the setup, the data/import cell, and the `ToyHyenaDenoiser` definition from the preceding section first. It previews recorded EEG trajectories, then trains the same architecture on Fp1 windows from 28 subjects and evaluates on eight held-out subjects. The target is the recorded EEG, and the added Gaussian noise is synthetic; this is not a clinical artifact-removal evaluation. Kaggle lists the dataset license as unknown, so check its terms and provenance before reuse.

The subsequent EEG classification experiment uses the supplied binary labels for `s00.csv` through `s35.csv`. These match the `Count quality` field in subject order in the [original PhysioNet dataset](https://physionet.org/content/eegmat/1.0.0/), a mental-arithmetic task measure rather than a clinical diagnosis. Run the same setup, model-definition, and EEG-loading cells first. A freshly initialized Hyena-style encoder learns from recorded windows with a subject-level stratified split; its per-window scores are aggregated before evaluation. The notebook reports a majority baseline, balanced accuracy, and the confusion matrix on eight held-out subjects. The small test set makes the results exploratory rather than clinical.

Section 6 uses all 19 channels and every complete 1,000-sample (two-second at 500 Hz) window. A small gated Hyena-style filter bank produces 16 learned scores per window, averaged before subject classification. Five stratified subject-level folds each use a separate inner subject validation split for early stopping; normalization and class weighting use only inner training subjects. The selected model is evaluated without refitting. The notebook reports one out-of-fold prediction per subject, a majority baseline, balanced accuracy, and pooled ROC AUC. Run the setup, section 3's data/import cell, section 4's EEG loading cell, and section 5's labels cell first. The incomplete tail of each recording is excluded and reported. CPU is the default; a compatible GPU can be selected in the training cell.

On the original five folds, a local GPU run achieved 0.611 accuracy, 0.515 balanced accuracy and 0.573 pooled ROC AUC, versus the majority baseline's 0.722 accuracy and 0.500 balanced accuracy. Four other fold assignments gave balanced accuracies from 0.396 to 0.527. These results do **not** establish a reliable signal: only 36 subjects are available, model variants were explored on the same data, and scores from different folds are not calibrated. The Kaggle files' first 500 Fp1 samples were checked against the corresponding PhysioNet task recordings; the original headers specify 500 Hz.

Section 7 downloads the pinned `promoter_all` train/test files from the [revised Nucleotide Transformer benchmark](https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised). It defaults to a reproducible stratified sample of 512 training and 256 test sequences, mean-pools frozen Evo 2 7B embeddings, and trains a scikit-learn logistic-regression probe. The supplied chromosome-held-out test split is preserved, and scaling is fitted on training embeddings only. Set both sample limits to `None` for all 30,000 training and 1,584 test sequences; this may take substantial GPU time. Sampled results are not directly comparable to full-benchmark results. The dataset card does not specify a license; check upstream data terms before reuse.

The promoter exercise pins the Evo 2 checkpoint revision and can save the pooled embeddings, labels, identifiers, and provenance locally to `data/promoter_evo2_7b.npz`. To train the probe again without a GPU or the original dataset, run the cache-load cell followed by the classifier cell, which plots ROC and precision–recall curves. Run Jupyter from the repository root or `notebooks/`. The file is Git-ignored because the dataset's redistribution terms are unspecified; Colab users must copy it to persistent storage.

A local run on an RTX PRO 4000 Blackwell used Evo 2 0.6.0, PyTorch 2.8.0/CUDA 12.8, and FlashAttention 2.8.3. On the default sampled split, the frozen-embedding probe achieved 0.832 accuracy, 0.826 F1, and 0.926 ROC AUC; the training-majority baseline achieved 0.500 accuracy. These are exploratory sample results, not full-benchmark results. The actual Colab setup remains untested.

## Local installation

Install [Miniforge](https://github.com/conda-forge/miniforge) (or another conda distribution), then from this directory run:

```bash
conda env create -f environment.yml
conda activate foundation-models-course
jupyter lab
```

`mamba env create -f environment.yml` works too. Open a notebook and run its cells in order. The introductory exercises run on a CPU, offline after installation. ProtBERT requires an internet connection for its first model download and substantial memory; a GPU is recommended for training. The toy examples use artificial data and do not establish biological performance.

For an existing local course environment, install the new EEG download dependency with `python -m pip install kagglehub`.

Review the [ProtBERT model card](https://huggingface.co/Rostlab/prot_bert) before use. It uses standard Transformers BERT code without remote model execution. The roughly 420M-parameter checkpoint is larger than ESM++ small, but needs no model-specific requirements. For an existing environment, install the model dependencies:

```bash
python -m pip install transformers peft scikit-learn
```

Restart Jupyter's kernel if this changes already imported packages. ProtBERT inputs must be uppercase and space-separated, with U/Z/O/B mapped to X; the notebook applies the same preprocessing for training and testing. LoRA targets attention query/value projections, while the newly initialized pooler and classifier are trained and saved in full. This is an initial, unpinned environment sketch; complete pretrained-model training has not yet been verified. GPU-enabled PyTorch installation depends on your platform; consult [PyTorch](https://pytorch.org/get-started/locally/) if the default installation does not detect your GPU.

## Optional: Evo 2 on an NVIDIA GPU

The Evo 2 section needs a separate environment and a large checkpoint; the shared environment is sufficient for the Hyena exercise. Follow the [official Evo 2 setup](https://github.com/ArcInstitute/evo2#setup), including its CUDA, PyTorch and FlashAttention requirements. The light installation supports 7B models. Install `jupyterlab`, `datasets`, `pandas`, `scikit-learn`, and `matplotlib` in that environment, launch Jupyter from it, and open the second notebook. Consult the upstream documentation for GPU memory and model terms. A hosted API is also available upstream if local hardware is unsuitable.
