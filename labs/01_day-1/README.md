# Day 1 notebooks - further work

Complementary, self-paced notebooks for the Day 1 blocks. Not required; bring questions to the ML Clinic.

The exception is the in-class notebook in the first row: we run it together during the session, one section per slide marker.

| Block | Notebook | What it covers |
|---|---|---|
| In class | `day-1-in-class.ipynb` | Run during the session; §1 = S1 *The engine*: one neuron, a layer as a matrix multiply, the MLP and its parameter count, loss, backward, update, the loop on digits |
| 02 Recap & what's different | `02_from-ml-to-dl.ipynb` | An MLP as another estimator, in scikit-learn and PyTorch; why standardise; a gradient-boosting baseline |
| 03 Training loop & backprop | `03_training-loop-and-backprop.ipynb` | Backprop by hand and by autograd, softmax + cross-entropy, gradient checks, the loop on MNIST (and in numpy) |
| 04 Making training work | `04_making-training-work.ipynb` | Fixing a broken run, gradient norms, batch size, optimisers, initialisation and batch norm, regularisation, Optuna |
| 05 CNNs & vision | `05_cnns-and-vision.ipynb` | A small CNN vs a fine-tuned ResNet-18 on CIFAR-10, learned filters, convolution by hand, your own images, long-tailed metrics |

The full self-study labs (1–3 hours each) are in `lab-series/`; see `lab-series/README.md` for which lab extends which notebook.
