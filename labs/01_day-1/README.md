# Day 1 notebooks - further work

Complementary, self-paced notebooks for the Day 1 sessions. Not required; bring questions to the ML Clinic.

The exceptions are the two in-class notebooks in the first rows: we run them together during the session, `day-1-in-class.ipynb` one section per slide marker in S2-S3, `day-1-transfer-learning.ipynb` as the whole second half of S4.

| Session | Notebook | What it covers |
|---|---|---|
| In class | `day-1-in-class.ipynb` | Run during the session; §1 = S2-S3 *The engine*: one neuron, a layer as a matrix multiply, the MLP and its parameter count, loss, backward, update, the loop on digits |
| In class | `day-1-transfer-learning.ipynb` | The second half of S4, run during the session (90 min, CPU; Henry demos the GPU path): transfer learning end to end on EuroSAT satellite tiles - pretrained backbone and new head, freeze what, augmentation, class imbalance and metrics, a confounder, thesis designs |
| S1 What is Deep Learning? | `02_from-ml-to-dl.ipynb` | An MLP as another estimator, in scikit-learn and PyTorch; why standardise; a gradient-boosting baseline |
| S3 The engine II (training) | `03_training-loop-and-backprop.ipynb` | Backprop by hand and by autograd, softmax + cross-entropy, gradient checks, the loop on MNIST (and in numpy) |
| Notebook · Making it work | `04_making-training-work.ipynb` | Fixing a broken run, gradient norms, batch size, optimisers, initialisation and batch norm, regularisation, Optuna |
| S4 Spatial data: CNNs | `05_cnns-and-vision.ipynb` | Own-time practice on the first half of S4: a small CNN on CIFAR-10 and its learned filters, convolution and pooling by hand, hand-written kernels, CNN vs MLP, your own images |

The full self-study labs (1–3 hours each) are in `lab-series/`; see `lab-series/README.md` for which lab extends which notebook.
