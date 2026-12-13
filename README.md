# Diabetes Classification with MLPs and KANs

A four-part experiment on diabetes classification comparing a PyTorch multilayer perceptron, an implementation built with the MyTorch library, alternative activation functions, and a Kolmogorov–Arnold Network.

## What it does

- Uses the Pima Indians Diabetes dataset to compare binary classifiers.
- Trains a PyTorch MLP baseline and recreates the dense-network path with the NumPy-based MyTorch layer, activation, loss, and optimizer components.
- Compares activation functions with the same MyTorch experiment structure.
- Imputes missing feature values, scales features, and evaluates the KAN and MLP with accuracy, F1, ROC-AUC, and a confusion matrix.

## Repository contents

- `phase1.ipynb` — PyTorch MLP baseline and preprocessing.
- `phase2.ipynb` — MLP training with MyTorch.
- `phase3.ipynb` — Activation-function comparison.
- `Phase4.ipynb` — Comparison of the KAN and MLP.
- `mytorch/` — Library components and experiment extensions.
- `diabetes.csv` — CSV used by the notebooks.

## Run or reproduce

Install JupyterLab, NumPy, pandas, matplotlib, scikit-learn, and PyTorch in a Python environment. Launch Jupyter from this directory, then run the notebooks in phase order. Choose a PyTorch build suitable for your platform.

## Notes

The notebooks include their original training settings. Compare recorded metrics using the split and preprocessing stated in each phase.
