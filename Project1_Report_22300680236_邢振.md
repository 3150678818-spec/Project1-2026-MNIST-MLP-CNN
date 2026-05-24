# Project 1: Neural Network and CNN on MNIST

**Course:** Neural Network and Deep Learning  
**Name:** 邢振  
**Student ID:** 22300680236  
**Date:** 2026-05-23

## 1. Introduction

This project implements basic neural-network components with NumPy and evaluates them on the provided MNIST dataset. The work includes a multi-layer perceptron (MLP) baseline, a simple convolutional neural network (CNN), and two additional studies: momentum optimization and robustness under Gaussian input noise.

All core operators are implemented manually without calling deep-learning libraries. The implemented components include the forward and backward propagation of a linear layer, softmax cross-entropy loss, a 2D convolution operator, max pooling, model definitions, stochastic gradient descent, momentum gradient descent, and learning-rate schedulers.

## 2. Implementation Details

### 2.1 Linear Layer and Cross-Entropy Loss

For an input mini-batch X with shape B by d, the linear layer computes Y = XW + b. The backward pass computes gradients with respect to W, b, and the input. The multi-class cross-entropy loss contains a numerically stable softmax. For label y_i, the loss is the average negative log probability of the true class.

### 2.2 MLP Baseline

The MLP baseline uses the architecture:

784 -> 128 -> 10,

with ReLU activation after the hidden layer. Images are flattened into 784-dimensional vectors and normalized to [0,1].

### 2.3 CNN Model

The CNN uses the following compact architecture:

1. custom 3 x 3 convolution, 1 input channel and 4 output channels, stride 1, padding 1;
2. ReLU;
3. 2 x 2 max pooling;
4. flattening;
5. fully connected classifier from 4 x 14 x 14 to 10 classes.

The CNN is deliberately small because the convolution operator is implemented directly in NumPy for transparency rather than speed.

### 2.4 Training Setting

The experiments use the provided MNIST dataset only. To make the hand-written NumPy CNN reproducible on CPU within reasonable time, the controlled experimental subset contains 2,000 training images, 500 validation images, and 1,000 test images. All compared models use the same data split.

The random seed is fixed at 309. Models are trained for 3 epochs with batch size 64. The MLP and CNN baseline use SGD with a multi-step learning-rate schedule. Momentum optimization is tested on the MLP with mu=0.9.

## 3. Main Results

| Model / Experiment | Validation Accuracy | Test Accuracy | Validation Loss | Test Loss |
|---|---:|---:|---:|---:|
| MLP baseline | 0.846 | 0.805 | 0.579 | 0.639 |
| CNN baseline | 0.822 | 0.811 | 0.591 | 0.604 |
| MLP + Momentum | 0.888 | 0.872 | 0.389 | 0.422 |

The MLP baseline reaches a validation accuracy of 84.6% and a test accuracy of 80.5%. The CNN baseline reaches a validation accuracy of 82.2% and a test accuracy of 81.1%. On this small CPU-friendly subset, CNN gives a slightly higher test accuracy than MLP, but a lower validation accuracy. This is plausible because the compact CNN has fewer fully connected parameters and uses spatial inductive bias, while the small training subset and the simple architecture limit its advantage.

## 4. Learning Curves

![Learning curves](codes/outputs/figures/learning_curves.png)

Both MLP and CNN reduce training and validation loss over epochs. The MLP converges faster at the beginning because its matrix multiplications are computationally direct and it has a relatively expressive hidden layer. The CNN learns more slowly but obtains comparable test performance with a much more structured representation.

## 5. MLP-vs-CNN Discussion

CNNs are usually more suitable than MLPs for image classification because convolution exploits local spatial structure and parameter sharing. An MLP treats every pixel location as an unrelated feature, while a convolution kernel learns local patterns such as edges or strokes and applies the same detector across the image.

In this implementation, the CNN test accuracy is 81.1%, compared with 80.5% for the MLP. The gap is modest because the CNN is intentionally small and is trained on a reduced subset for CPU efficiency. A deeper CNN or longer training on all 60,000 images would likely improve the CNN result further.

## 6. Additional Direction 1: Momentum Optimization

The first additional direction is optimization. I implemented momentum gradient descent:

$$
v_t = \mu v_{t-1} - \eta 
abla L(	heta_t), \quad 	heta_{t+1} = 	heta_t + v_t.
$$

With mu=0.9, MLP + Momentum improves validation accuracy from 84.6% to 88.8%, and test accuracy from 80.5% to 87.2%. This suggests that momentum helps accelerate optimization and smooth mini-batch gradient noise.

## 7. Additional Direction 2: Robustness Analysis

The second additional direction is robustness analysis. I evaluated the trained CNN on test images perturbed by Gaussian noise with standard deviation sigma=0.20, clipped to [0,1].

| CNN Evaluation | Test Accuracy |
|---|---:|
| Clean test images | 0.811 |
| Gaussian-noisy test images, sigma=0.20 | 0.742 |

Accuracy drops from 81.1% to 74.2%. The model is therefore reasonably sensitive to pixel-level noise. This is expected because training uses clean images only, and no explicit data augmentation or denoising regularization is applied.

## 8. Detailed Visualization

### 8.1 Confusion Matrix

![CNN confusion matrix](codes/outputs/figures/cnn_confusion_matrix.png)

The confusion matrix shows that some visually similar digits remain difficult. For example, errors appear among digits with similar stroke patterns such as 3/5, 4/9, and 7/9. This is consistent with common MNIST classification errors.

### 8.2 Convolution Kernels

![CNN kernels](codes/outputs/figures/cnn_kernels.png)

The learned convolution kernels are small local filters. Even in this compact CNN, these filters provide spatial feature extraction before the final classifier.

## 9. Reproducibility and Files

Main implemented files:

- `codes/mynn/op.py`: `Linear`, `MultiCrossEntropyLoss`, `conv2D`, `MaxPool2D`, `Flatten`, `Dropout`.
- `codes/mynn/models.py`: `Model_MLP` and `Model_CNN`.
- `codes/mynn/optimizer.py`: `SGD` and `MomentGD`.
- `codes/mynn/lr_scheduler.py`: `MultiStepLR` and `ExponentialLR`.
- `codes/mynn/runner.py`: training and evaluation loop.
- `codes/run_project1_experiments.py`: reproducible experiment script.

Generated outputs:

- `codes/outputs/results_summary.json`
- `codes/outputs/cnn_confusion_matrix.csv`
- `codes/outputs/figures/learning_curves.png`
- `codes/outputs/figures/cnn_confusion_matrix.png`
- `codes/outputs/figures/cnn_kernels.png`
- `codes/outputs/models/.../best_model.pickle`

To reproduce the experiments, run:

```bash
cd codes
python run_project1_experiments.py
```

## 10. Conclusion

This project completes the required MLP and CNN implementation using NumPy. The experiments show that both models learn meaningful MNIST classifiers. The CNN has a clearer image-specific inductive bias and slightly better test accuracy in this controlled run, while the MLP converges quickly on the small subset. Momentum provides the largest improvement among the tested modifications. Robustness analysis shows that Gaussian noise reduces CNN accuracy, indicating that clean-data training alone does not guarantee stable predictions under input perturbations.
