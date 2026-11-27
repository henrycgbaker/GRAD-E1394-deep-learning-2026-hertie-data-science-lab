# Day 1 — further reading (optional)

Nobody is expected to read primary texts for this workshop. The mathematical detail is folded into the slides; this is where to go *after* that if your thesis needs more.

**How to use this page.** ★ marks the one or two items to start with in each section. "D2L" is Zhang, Lipton, Li & Smola, *Dive into Deep Learning* (Cambridge University Press, 2023; free at [d2l.ai](https://d2l.ai), arXiv:2106.11342), a free, comprehensive textbook with runnable code; "Prince" is S. J. D. Prince, *Understanding Deep Learning* (MIT Press, 2023; free at [udlbook.github.io](https://udlbook.github.io/udlbook/)). Companion-note pointers are week (W) and section (§) numbers in the DL companion notes, with section titles so they survive renumbering.

## S0-S1 orientation and map {#01}

**Companion notes:** W1 §1 *What is Deep Learning?* (§1.1 the learning problem, §1.3 historical context); §3 *Machine Learning vs Deep Learning* (§3.1 feature engineering vs feature learning, §3.3 when to use which); §6 *Modern Deep Learning Architectures* (MLPs, CNNs, RNNs, transformers, GNNs on one page); §7 *Deep Learning in Policy Context* (ethics, transparency, robustness, environmental impact); §8 *Summary and Looking Ahead*.

**Papers / chapters:**

- ★ Chatsiou, K., & Jankin Mikhaylov, S. (2020). Deep Learning for political science. In L. Curini & R. Franzese (Eds.), *The SAGE Handbook of Research Methods in Political Science and International Relations*. SAGE. arXiv:2005.06540. *(2024 course, session 1.)*
- LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep Learning. *Nature*, 521, 436–444. doi:10.1038/nature14539
- D2L ch. 1 *Introduction* (kinds of learning problems, roots, the road to Deep Learning).
- Prince ch. 1 *Introduction* and ch. 21 *Deep Learning and ethics*.
- Deutscher Bundestag (2024). Antwort der Bundesregierung on the use of AI in the federal administration. Drucksache 20/11648. *(The "Deep Learning inside government" slide.)*
- Moshe, Z., Metzger, A., Elidan, G., Kratzert, F., Nevo, S., & El-Yaniv, R. (2020). HydroNets: Leveraging river structure for hydrologic modeling. arXiv:2007.00595
- Roberts, M., Driggs, D., Thorpe, M., et al. (2021). Common pitfalls and recommendations for using machine learning to detect and prognosticate for COVID-19 using chest radiographs and CT scans. *Nature Machine Intelligence*, 3, 199–217. doi:10.1038/s42256-021-00307-0
- Maslej, N., Fattorini, L., Perrault, R., et al. (2024). *The AI Index 2024 Annual Report*. Stanford Institute for Human-Centered AI. arXiv:2405.19522 — for the milestones and the scale numbers (also in the Day 2 thesis section).

**Other:**

- ★ 3Blue1Brown, *Neural networks* video series, chapter 1 "But what is a neural network?" (YouTube, 2017) — 20 minutes that set up the whole of Day 1.
- [`extras/policy-and-society/`](../../extras/policy-and-society/index.html) — the policy debates the workshop only names (deepfakes, surveillance, labour, oversight), with the 2024 seminar readings.
- [`extras/python-foundations/`](../../extras/python-foundations/index.html) and [`lab-series/lab-01_python-foundations.ipynb`](../../lab-series/lab-01_python-foundations.ipynb) if the Python is rusty.

## S1-S2 recap and what's different {#02}

**Companion notes:** W1 §1 (§1.1–§1.2 the learning problem formally, §1.3 history); §2 *Learning Paradigms*; §3 *Machine Learning vs Deep Learning* (§3.2 why Deep Learning works, §3.3 when to use which); §4 *Universal Approximation Theorem* (§4.1–§4.4, including why depth matters); §5 *Representation Learning* (§5.2 good representations, §5.3 the manifold hypothesis); §6 *Modern Deep Learning Architectures* (architectures as inductive bias). W2 §1 *Neural Network Fundamentals* (§1.1 notation), §2 *Single-Layer Neural Networks*, §3 *Activation Functions*, §5 *Capacity and Expressiveness*.

**Papers / chapters:**

- ★ D2L ch. 5 *Multilayer Perceptrons* (§5.1 MLPs, §5.2 implementation) and ch. 3–4 (linear and softmax regression as one-layer networks) — the recap in textbook form.
- Bengio, Y., Courville, A., & Vincent, P. (2013). Representation learning: A review and new perspectives. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 35(8), 1798–1828. arXiv:1206.5538
- Prince ch. 3 *Shallow neural networks* and ch. 4 *Deep neural networks* (the clearest visual treatment of why depth helps).
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press (deeplearningbook.org) — ch. 3 *Probability and information theory* (the 2024 supplement) and ch. 6 *Deep feedforward networks*.
- Universal approximation and depth (the fold): Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. *Mathematics of Control, Signals and Systems*, 2(4), 303–314 · Hornik, K. (1991). Approximation capabilities of multilayer feedforward networks. *Neural Networks*, 4(2), 251–257 · Leshno, M., Lin, V. Ya., Pinkus, A., & Schocken, S. (1993). Multilayer feedforward networks with a nonpolynomial activation function can approximate any function. *Neural Networks*, 6(6), 861–867 · Lu, Z., Pu, H., Wang, F., Hu, Z., & Wang, L. (2017). The expressive power of neural networks: A view from the width. *NeurIPS*. arXiv:1709.02540 · Telgarsky, M. (2016). Benefits of depth in neural networks. *COLT*. arXiv:1602.04485 · Eldan, R., & Shamir, O. (2016). The power of depth for feedforward neural networks. *COLT*. arXiv:1512.03965
- Turk, M., & Pentland, A. (1991). Eigenfaces for recognition. *Journal of Cognitive Neuroscience*, 3(1), 71–86. *(The eigenfaces fold.)*
- The history fold: McCulloch, W. S., & Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity. *Bulletin of Mathematical Biophysics*, 5, 115–133 · Rosenblatt, F. (1958). The perceptron. *Psychological Review*, 65(6), 386–408 · Minsky, M., & Papert, S. (1969). *Perceptrons*. MIT Press · Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536 · Hinton, G. E., Osindero, S., & Teh, Y.-W. (2006). A fast learning algorithm for deep belief nets. *Neural Computation*, 18(7), 1527–1554 · Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. *CVPR* · Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. *NeurIPS*.

**Other:**

- ★ Olah, C. (2014). "Neural networks, manifolds, and topology" (colah.github.io) — the manifold picture behind "a learned feature map".
- TensorFlow Playground (playground.tensorflow.org) — watch a hidden layer bend the decision boundary; try XOR with and without a hidden layer.
- Notebook [`labs/01_day-1/02_from-ml-to-dl.ipynb`](../../labs/01_day-1/02_from-ml-to-dl.ipynb); self-study labs [`lab-series/lab-01_python-foundations.ipynb`](../../lab-series/lab-01_python-foundations.ipynb) and [`lab-series/lab-02_feedforward-networks.ipynb`](../../lab-series/lab-02_feedforward-networks.ipynb); [`extras/python-foundations/`](../../extras/python-foundations/index.html).

## S2-S3 training loop and backprop {#03}

**Companion notes:** W2 §3 *Activation Functions*; §4 *Output Layers and Loss Functions* (§4.2 softmax, §4.3 losses from maximum likelihood); §6 *Gradient Descent*; §7 *Backpropagation* (§7.2 computational graphs, §7.4 matrix form, §7.6 worked example); §8 *Parameters vs Hyperparameters*. W3 §2 *Multivariate Chain Rule*; §3 *Multiple Output Nodes* (§3.4 softmax + cross-entropy); §4 *Deeper Networks*; §5 *Vectorisation*; §6 *Vectorised Backpropagation*.

**Papers / chapters:**

- ★ Ng, A. (with T. Ma). *CS229 Lecture Notes*, Stanford University — the chapter "Deep Learning" (neural networks, backpropagation, vectorisation); current edition at cs229.stanford.edu. *(2024 course, session 3.)*
- D2L §2.5 *Automatic differentiation*, §5.3 *Forward propagation, backward propagation, and computational graphs*, §12.4–12.5 *Stochastic and minibatch gradient descent*.
- Prince ch. 5 *Loss functions*, ch. 6 *Fitting models*, ch. 7 *Gradients and initialization* (§7.1–7.4 backpropagation).
- Goodfellow et al. (2016), §6.5 *Back-propagation and other differentiation algorithms*.
- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536. doi:10.1038/323533a0
- Baydin, A. G., Pearlmutter, B. A., Radul, A. A., & Siskind, J. M. (2018). Automatic differentiation in machine learning: A survey. *Journal of Machine Learning Research*, 18(153), 1–43. arXiv:1502.05767
- Paszke, A., Gross, S., Massa, F., et al. (2019). PyTorch: An imperative style, high-performance Deep Learning library. *NeurIPS*. arXiv:1912.01703
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324. *(MNIST.)*

**Other:**

- ★ Karpathy, A. (2022). "The spelled-out intro to neural networks and backpropagation: building micrograd" (*Neural Networks: Zero to Hero*, YouTube) — autograd built from nothing in two hours.
- 3Blue1Brown, *Neural networks* chapters 2–4 ("Gradient descent", "What is backpropagation really doing?", "Backpropagation calculus").
- Olah, C. (2015). "Calculus on computational graphs: Backpropagation" (colah.github.io); Karpathy, A. (2016). "Yes you should understand backprop" (Medium).
- PyTorch docs: the *Learn the Basics* tutorials (Tensors; Datasets & DataLoaders; Build the Neural Network; Automatic Differentiation with `torch.autograd`; Optimizing Model Parameters), the "Autograd mechanics" note, and J. Howard's tutorial "What is `torch.nn` *really*?".
- Notebook [`labs/01_day-1/03_training-loop-and-backprop.ipynb`](../../labs/01_day-1/03_training-loop-and-backprop.ipynb); self-study lab [`lab-series/lab-02_feedforward-networks.ipynb`](../../lab-series/lab-02_feedforward-networks.ipynb); for broadcasting, classes and `nn.Module`, [`extras/python-foundations/`](../../extras/python-foundations/index.html).

## Notebook: making training work {#04}

**Companion notes:** W3 §7 *Mini-Batch Gradient Descent*; §8 *Training Process* (generalisation, data splits, early stopping); §9 *Performance Metrics*; §10 *Training Tips* (under- and overfitting, debugging); §11 *Vanishing Gradient Problem* (ReLU, batch normalisation, residual connections); §12 *Regularisation Techniques* (weight decay, L1, dropout, augmentation); §13 *Optimisation Landscape* (§13.3 the role of initialisation); §14 *Optimiser Variants* (momentum, adaptive methods, Adam, §14.4 learning-rate scheduling). W2 §3.6 *The Dying ReLU Problem*.

**Papers / chapters:**

- ★ D2L §5.4 *Numerical stability and initialization*, §5.5 *Generalization in Deep Learning*, §5.6 *Dropout*, §3.7 *Weight decay*, §8.5 *Batch normalization*, ch. 12 *Optimization algorithms* (§12.6 momentum, §12.8 RMSProp, §12.10 Adam, §12.11 learning-rate scheduling), ch. 19 *Hyperparameter optimization*.
- Prince ch. 6 *Fitting models* (§6.3–6.4 momentum, Adam), ch. 7 *Gradients and initialization*, ch. 9 *Regularization*, ch. 11 *Residual networks* (§11.4 batch normalization).
- Initialisation: Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *AISTATS*, PMLR 9, 249–256 · He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification. *ICCV*. arXiv:1502.01852
- Normalisation and residuals: Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *ICML*. arXiv:1502.03167 · Santurkar, S., Tsipras, D., Ilyas, A., & Madry, A. (2018). How does batch normalization help optimization? *NeurIPS*. arXiv:1805.11604 · He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*. arXiv:1512.03385 · Veit, A., Wilber, M., & Belongie, S. (2016). Residual networks behave like ensembles of relatively shallow networks. *NeurIPS*. arXiv:1605.06431
- Regularisation: Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, 15(56), 1929–1958 · Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation. *ICML*. arXiv:1506.02142
- Optimisers and the landscape: Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*. arXiv:1412.6980 · Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*. arXiv:1711.05101 · Dauphin, Y. N., Pascanu, R., Gulcehre, C., Cho, K., Ganguli, S., & Bengio, Y. (2014). Identifying and attacking the saddle point problem in high-dimensional non-convex optimization. *NeurIPS*. arXiv:1406.2572 · Hochreiter, S., & Schmidhuber, J. (1997). Flat minima. *Neural Computation*, 9(1), 1–42 · Keskar, N. S., Mudigere, D., Nocedal, J., Smelyanskiy, M., & Tang, P. T. P. (2017). On large-batch training for Deep Learning: Generalization gap and sharp minima. *ICLR*. arXiv:1609.04836 · Li, H., Xu, Z., Taylor, G., Studer, C., & Goldstein, T. (2018). Visualizing the loss landscape of neural nets. *NeurIPS*. arXiv:1712.09913
- Tuning: Smith, L. N. (2017). Cyclical learning rates for training neural networks. *WACV*. arXiv:1506.01186 · Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13, 281–305 · Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*. arXiv:1907.10902
- Ruder, S. (2016). An overview of gradient descent optimization algorithms. arXiv:1609.04747

**Other:**

- ★ Karpathy, A. (2019). "A recipe for training neural networks" (karpathy.github.io) — the debugging habits behind the "broken run" demo.
- Godbole, V., Dahl, G. E., Gilmer, J., Shallue, C. J., & Nado, Z. (2023). *Deep Learning Tuning Playbook* (github.com/google-research/tuning_playbook).
- Karpathy, A. (2022). "Building makemore Part 3: Activations & gradients, BatchNorm" (YouTube) — per-layer activation and gradient statistics, as in the notebook.
- Goh, G. (2017). "Why momentum really works". *Distill*. doi:10.23915/distill.00006
- PyTorch docs: `torch.optim` and `torch.optim.lr_scheduler`, `torch.nn.init`, `torch.nn.utils.clip_grad_norm_`, and the tutorial "Visualizing models, data, and training with TensorBoard"; the Optuna documentation ("Tutorial" and "Key features").
- Notebook [`labs/01_day-1/04_making-training-work.ipynb`](../../labs/01_day-1/04_making-training-work.ipynb); self-study labs [`lab-series/lab-03_training-diagnostics.ipynb`](../../lab-series/lab-03_training-diagnostics.ipynb) and [`lab-series/lab-02_feedforward-networks.ipynb`](../../lab-series/lab-02_feedforward-networks.ipynb); [`extras/uncertainty/`](../../extras/uncertainty/index.html) (MC dropout); [`extras/python-foundations/`](../../extras/python-foundations/index.html).

## S4 cnns and vision {#05}

**Companion notes:** W4 §2 *Why Convolutional Layers?* through §15 *Feature Visualisation* — in particular §4 *The Convolution Operation*, §5–§6 output dimensions, stride and padding, §7 *Pooling Layers*, §8 *Multi-Channel Convolutions*, §9 *Translation Equivariance and Invariance*, §10 *Receptive Field*, §11 *Backpropagation Through Convolutions*, §12 *LeNet*, §13 design principles, §15 feature visualisation; §16 is a one-page summary. W5 §1 *Labelled Data and Augmentation* (incl. active learning, model-assisted labelling); §2 *Modern CNN Architectures* (VGG, GoogLeNet, ResNet, DenseNet, EfficientNet); §3 *Transfer Learning and Fine-Tuning*. Skipped in the workshop: W5 §4 *Object Detection* and §5 *Semantic Segmentation* (see `extras/detection-segmentation/`).

**Papers / chapters:**

- D2L ch. 7 *Convolutional neural networks* (§7.1–7.6), ch. 8 *Modern convolutional neural networks* (§8.1 AlexNet, §8.2 VGG, §8.3 NiN, §8.4 GoogLeNet, §8.6 ResNet, §8.7 DenseNet), §14.1 *Image augmentation*, §14.2 *Fine-tuning*; §14.3–14.11 for detection and segmentation.
- ★ Finer, M., Novoa, S., Weisse, M. J., Petersen, R., Mascaro, J., Souto, T., Stearns, F., & Martinez, R. G. (2018). Combating deforestation: From satellite to intervention. *Science*, 360(6395), 1303–1305. doi:10.1126/science.aat1203 *(2024 course, session 4.)*
- Kerner, H., Tseng, G., Becker-Reshef, I., Nakalembe, C., Barker, B., Munshell, B., Paliyam, M., & Hosseini, M. (2020). Rapid response crop maps in data sparse regions. *KDD 2020 Workshop on Humanitarian Mapping*. arXiv:2006.16866 *(2024 course, session 4; the Togo row of the policy table.)*
- Kruitwagen, L., Story, K. T., Friedrich, J., Byers, L., Skillman, S., & Hepburn, C. (2021). A global inventory of photovoltaic solar energy generating units. *Nature*, 598, 604–610. doi:10.1038/s41586-021-03957-7 *(2024 course, session 5.)*
- Liu, W., Anguelov, D., Erhan, D., Szegedy, C., Reed, S., Fu, C.-Y., & Berg, A. C. (2016). SSD: Single shot multibox detector. *ECCV*. arXiv:1512.02325 *(2024 course, session 5; detection is skipped in the workshop.)*
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*. arXiv:1505.04597 *(2024 course, session 5; segmentation is skipped in the workshop.)*
- Prince ch. 10 *Convolutional networks* and ch. 11 *Residual networks*.
- The architecture line: LeCun et al. (1998), see S2-S3 · Krizhevsky et al. (2012), see S1-S2 · Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *ICLR*. arXiv:1409.1556 · Lin, M., Chen, Q., & Yan, S. (2014). Network in network. *ICLR*. arXiv:1312.4400 · Szegedy, C., Liu, W., Jia, Y., et al. (2015). Going deeper with convolutions. *CVPR*. arXiv:1409.4842 · He et al. (2016), ResNet, see Making it work · Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. *CVPR*. arXiv:1608.06993 · Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*. arXiv:1905.11946
- Transfer and what layers learn: Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? *NeurIPS*. arXiv:1411.1792 · Zeiler, M. D., & Fergus, R. (2014). Visualizing and understanding convolutional networks. *ECCV*. arXiv:1311.2901 · Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). DINOv2: Learning robust visual features without supervision. *Transactions on Machine Learning Research*. arXiv:2304.07193
- Policy imagery and its limits: Jean, N., Burke, M., Xie, M., Davis, W. M., Lobell, D. B., & Ermon, S. (2016). Combining satellite imagery and machine learning to predict poverty. *Science*, 353(6301), 790–794. doi:10.1126/science.aaf7894 · Norouzzadeh, M. S., Nguyen, A., Kosmala, M., et al. (2018). Automatically identifying, counting, and describing wild animals in camera-trap images with Deep Learning. *PNAS*, 115(25), E5716–E5725. doi:10.1073/pnas.1719367115 · Buolamwini, J., & Gebru, T. (2018). Gender shades: Intersectional accuracy disparities in commercial gender classification. *FAT\* 2018*, PMLR 81, 77–91.
- Dumoulin, V., & Visin, F. (2016). A guide to convolution arithmetic for Deep Learning. arXiv:1603.07285 — every output-size formula, with pictures.

**Other:**

- ★ Olah, C., Mordvintsev, A., & Schubert, L. (2017). "Feature visualization". *Distill*. doi:10.23915/distill.00007 — the edges → textures → parts → objects figure.
- Stanford CS231n course notes, "Convolutional neural networks" and "Transfer learning" (cs231n.github.io).
- 3Blue1Brown (2022). "But what is a convolution?" (YouTube).
- PyTorch docs: "Transfer learning for computer vision" tutorial, the `torchvision.models` page (pretrained weights and their transforms), `torchvision.transforms.v2`; the Hugging Face Transformers task guide "Image classification".
- In-class notebook [`labs/01_day-1/day-1-transfer-learning.ipynb`](../../labs/01_day-1/day-1-transfer-learning.ipynb) (transfer learning end to end); own-time practice [`labs/01_day-1/05_cnns-and-vision.ipynb`](../../labs/01_day-1/05_cnns-and-vision.ipynb); self-study labs [`lab-series/lab-04_cnns.ipynb`](../../lab-series/lab-04_cnns.ipynb) and [`lab-series/lab-05_modern-cnns-transfer.ipynb`](../../lab-series/lab-05_modern-cnns-transfer.ipynb); handouts [`extras/detection-segmentation/`](../../extras/detection-segmentation/index.html) (the skipped topics) and [`extras/policy-and-society/`](../../extras/policy-and-society/index.html) (surveillance).
