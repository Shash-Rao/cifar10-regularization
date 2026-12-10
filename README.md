# Evaluating the Effects of Regularization on CNN Robustness

## Overview

This project investigates the effects of Cutout, Mixup, and auxiliary rotation prediction on the classification accuracy and robustness of ResNet-20 on CIFAR-10. We evaluate these techniques individually and in combination across clean images, natural image corruptions, and FGSM adversarial examples.

The project is implemented in PyTorch within a single [Jupyter notebook](cnn_regularization.ipynb), which contains the implementation, experiments, and saved results.

## Environment Setup

The experiments were conducted using Python 3.12, PyTorch, and CUDA 13.0.

Create and activate a Python 3.12 virtual environment, then install the dependencies:

```sh
python -m pip install torch==2.14.0+cu130 torchvision==0.29.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

Download the CIFAR-10 dataset:

```sh
python -c "from torchvision.datasets import CIFAR10; CIFAR10('data', train=True, download=True)"
```

## Running the Notebook

Open `cnn_regularization.ipynb` in a Jupyter-compatible editor and select the configured Python environment as the kernel.

Training and evaluation are disabled by default. The saved results can be viewed without running any cells.

To reproduce the experiments, enable the corresponding training, corruption generation, and evaluation options in the notebook and run the sections in order.

Datasets, model checkpoints, and generated evaluation files are stored locally and are not included in the repository.