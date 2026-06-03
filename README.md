# Deep Neural Networks (MLP) for Regression and Classification

This project explores the design, training, and evaluation of Multilayer Perceptron (MLP) neural networks for two machine learning tasks:

* **Regression:** Temperature prediction using the Weather Jena dataset.
* **Classification:** Detection of 13 operating and fault conditions in electric motors using the ITSC dataset.

## Features

* Implementation of baseline MLP architectures in PyTorch.
* Comparison of shallow, deep, and wide neural networks.
* Evaluation of Batch Normalization, Dropout, and AdamW regularization.
* Performance analysis using RMSE, R², Accuracy, and F1-Score.
* Visualization of learning curves and confusion matrices.

## Datasets

### Weather Jena

Historical weather measurements including temperature, humidity, atmospheric pressure, and wind variables. The objective is to predict temperature as a continuous variable.

### ITSC

Electric motor dataset containing one healthy condition and twelve fault conditions distributed across different phases and severity levels.

## Technologies

* Python
* PyTorch
* NumPy
* Pandas
* Matplotlib
* Scikit-learn

## Objective

Analyze how network depth, width, and regularization techniques affect the performance of deep neural networks in both regression and multiclass classification problems.
