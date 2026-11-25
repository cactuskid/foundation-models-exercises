# Biological foundation models: notebook sketches

Two introductory notebooks, intended as a starting point for a course:

1. [LoRA and ESM++](notebooks/01_lora_esm.ipynb): a low-rank matrix exercise followed by a tiny protein-classification fine-tuning example.
2. [Hyena and Evo 2](notebooks/02_hyena_evo2.ipynb): causal convolution and gating exercises, optional Evo 2 inference, and a CPU-only trained Hyena-style waveform denoiser.

## Google Colab

Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and upload either file from `notebooks/`. Run the setup cell at the start of each notebook before importing packages. Both notebooks detect Colab with `"google.colab" in sys.modules` and install into the active Python environment using `sys.executable -m pip`; outside Colab, they leave the environment unchanged. The LoRA notebook installs the ESM++ model requirements and PEFT as well as the exercise dependencies. The Hyena notebook installs the CPU exercise dependencies first, with a separate optional Evo 2 setup cell. If already imported packages were upgraded, restart the runtime and rerun from the setup cell. Dependencies must be reinstalled in each new runtime. Save a copy or download your work because runtime files are temporary.

Run the introductory exercises on the default CPU runtime. For ESM++, select **Runtime → Change runtime type → GPU** before running the notebook. For optional Evo 2 inference, select an Ampere-or-newer GPU (such as A100 or L4, not T4), rerun the initial setup, and run the optional GPU setup cell. It checks for CUDA development tools and a C++ compiler, installs FlashAttention build prerequisites and the light 7B stack without Transformer Engine, preserves the active PyTorch version, and verifies imports in a fresh Python process. It does not install GPU drivers or download model weights. Enough GPU memory is still required; Colab hardware varies and the model may not fit on the GPU assigned. The toy Hyena exercise does not require this optional installation. Neither model section has been tested on Colab yet.

The final waveform-denoising section is independent of Evo 2: run the initial setup, then that section's cells directly on CPU. It trains four shared causal filters with learned input/output gates on noisy sums of sine waves, using clean sums as targets. It reports test MSE/RMSE against the unchanged noisy-input baseline on independently generated examples and plots the learned filters and reconstructions. This simplified synthetic experiment is not a full Hyena implementation.

## Local installation

Install [Miniforge](https://github.com/conda-forge/miniforge) (or another conda distribution), then from this directory run:

```bash
conda env create -f environment.yml
conda activate foundation-models-course
jupyter lab
```

`mamba env create -f environment.yml` works too. Open a notebook and run its cells in order. The introductory exercises run on a CPU, offline after installation. ESM++ requires an internet connection for its first model download and substantial memory; a GPU is recommended for training. The toy examples use artificial data and do not establish biological performance.

The ESM++ model executes code downloaded from its Hugging Face repository (`trust_remote_code=True`). Review the [model card](https://huggingface.co/Synthyra/ESMplusplus_small) and its requirements before use. Before running the model section locally, install its published requirements into the active course environment:

```bash
python -m pip install -r https://huggingface.co/Synthyra/ESMplusplus_small/resolve/main/requirements.txt peft
```

Restart Jupyter's kernel if this changes already imported packages. This is an initial, unpinned environment sketch: the model's remote code and package requirements may change, and the complete installation and model training have not yet been verified together. GPU-enabled PyTorch installation depends on your platform; consult [PyTorch](https://pytorch.org/get-started/locally/) if the default installation does not detect your GPU.

## Optional: Evo 2 on an NVIDIA GPU

The Evo 2 section needs a separate environment and a large checkpoint; the shared environment is sufficient for the Hyena exercise. Follow the [official Evo 2 setup](https://github.com/ArcInstitute/evo2#setup), including its CUDA, PyTorch and FlashAttention requirements. The light installation supports 7B models. Install `jupyterlab` in that environment, launch Jupyter from it, and open the second notebook. Consult the upstream documentation for GPU memory and model terms. A hosted API is also available upstream if local hardware is unsuitable.
