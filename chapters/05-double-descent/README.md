# Chapter 5: Double Descent

Watch the connected video: https://www.youtube.com/watch?v=z64a7USuGX0

## Notebook Map

- `05_double_descent.ipynb`
  - Setup – imports, data, support methods
  - Learning from data – polynomial curve fitting, the U-shaped test error curve
  - AlexNet & overfitting – weight decay as ridge regression
  - Rethinking generalization – memorizing random labels
  - The double descent hypothesis – random Fourier features
  - Double descent with polynomial curve fitting – the interpolation threshold, minimum norm fits, Legendre vs Vandermonde
  - But why? – all fits together, gradient descent finds the minimum norm fit
  - The bias-variance trade-off – bias and variance across the interpolation threshold

The notebook needs only numpy, matplotlib, and scikit-learn, and runs in a few
seconds on a CPU – no downloads or training runs. The random label and random
Fourier feature experiments are small versions of [Zhang et al. 2016] and
[Belkin et al. 2018], using scikit-learn's built in handwritten digits dataset
in place of CIFAR, ImageNet, and MNIST. Figure 5.11 ([Nakkiran et al. 2019]) is
skipped, since reproducing it means training 64 ResNet18 models for 4,000 epochs
each.
