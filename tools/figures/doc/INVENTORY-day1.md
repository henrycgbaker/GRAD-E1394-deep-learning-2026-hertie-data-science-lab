# Day 1 figure inventory

One row per figure placement in the Day 1 doc. *Script* is the file in `scripts/` that draws it; *output* is the file it writes.
161 placements have a script; 28 do not (marked `<!-- no script figure -->` in the doc).


## Intro & Outline

| # | Slide / heading | Figure | Script → output |
|---|---|---|---|
| 1 |  |  | `s0-workshop-map.py` → `s0-workshop-map.png` |

## S1 v2 · What is deep learning?

| # | Slide / heading | Figure | Script → output |
|---|---|---|---|
| 1 | Location on the map | The workshop map: the practice layer, architectures by data type, and one shared training  | `s0-workshop-map.py` → `s0-workshop-map.png` |
| 2 | The 101 | Data science contains machine learning contains deep learning (code version) | `s0-ds-ml-dl.py` → `s0-ds-ml-dl.png` |
| 3 | The 101 | A network with two hidden layers and one identity output unit (simple, v2) | `gen_net_layers_v2.py` → `s1-mlp-two-hidden-v2-simple.png` |
| 4 | The 101 | A network with two hidden layers and one identity output unit (full, v2) | `gen_net_layers_v2.py` → `s1-mlp-two-hidden-v2.png` |
| 5 | Each layer re-describes the one before | Learning representations, layer by layer: pixels, edges, textures, patterns, parts, object | `gen_ladder_v3.py` → `s1-representation-ladder-v3.png` |
| 6 | Feature learning moves inside the model | Four ways to get from input to output (code version) | `s0-four-ways.py` → `s0-four-ways.png` |
| 7 | C · DL means architectural choices 🏛️ | Convolutional network | `gen_architectures.py` → `s1-arch-cnn.png` |
| 8 | C · DL means architectural choices 🏛️ | Recurrent network | `gen_architectures.py` → `s1-arch-rnn.png` |
| 9 | C · DL means architectural choices 🏛️ | LSTM cell | `gen_architectures.py` → `s1-arch-lstm.png` |
| 10 | C · DL means architectural choices 🏛️ | U-Net | `gen_architectures.py` → `s1-arch-unet.png` |
| 11 | C · DL means architectural choices 🏛️ | Graph network | `gen_architectures.py` → `s1-arch-gnn.png` |
| 12 | C · DL means architectural choices 🏛️ | Transformer block | `gen_attention.py` → `s1-arch-transformer.png` |
| 13 | C · DL means architectural choices 🏛️ | Self-attention | `gen_attention.py` → `s1-self-attention.png` |
| 14 | C · DL means architectural choices 🏛️ | Multi-head attention | `gen_attention.py` → `s1-multi-head.png` |

## S2 v2 · The engine I (inference)

| # | Slide / heading | Figure | Script → output |
|---|---|---|---|
| 1 | Location on the map | Map with the MLP column in colour (middle column renamed 'spatial data & images') | `s0-workshop-map.py` → `s1-map-mlp.png` |
| 2 | DL's humble workhorse: the Multi-Layer Perceptron (MLP) | A network with d inputs, H hidden units and one output, coloured by layer (simple) | `gen_fig24.py` → `s1-net-single-hidden-simple.png` |
| 3 | DL's humble workhorse: the Multi-Layer Perceptron (MLP) | Building the network step by step (simple) | `gen_net_layers.py` → `s1-net-build-simple.gif` |
| 4 | Explanation | A network with d inputs, H hidden units and one output, coloured by layer (full) | `gen_fig24.py` → `s1-net-single-hidden.png` |
| 5 | The workhorse's workhorse: a neuron | One artificial neuron (simple), with z labelled pre-activation and h labelled activation ( | `gen_neuron_v2.py` → `s1-neuron-simple-v2.png` |
| 6 | Explanation | One artificial neuron (full: formulas and shapes), with z labelled pre-activation and h la | `gen_neuron_v2.py` → `s1-neuron-v2.png` |
| 7 | Sigmoid | Sigmoid and its derivative (max slope 0.25) | `gen_activations_split.py` → `s1-activation-sigmoid.png` |
| 8 | ReLU | ReLU and its derivative (0 or 1) | `gen_activations_split.py` → `s1-activation-relu.png` |
| 9 | A neuron is a regression | One artificial neuron (simple), with z labelled pre-activation and h labelled activation ( | `gen_neuron_v2.py` → `s1-neuron-simple-v2.png` |
| 10 | The same neuron, in regression notation | The same neuron in classical logistic-regression notation: predictors x, coefficients beta | `gen_neuron_logit.py` → `s1-neuron-logit-simple.png` |
| 11 | A neuron is a linear classifier | A single neuron as a linear classifier in 2-D: the line z = xw + b = 0, z > 0 and z < 0 bo | `s1-hyperplane-v2.py` → `s1-hyperplane-2d-v2.png` |
| 12 | A neuron in $d$ dimensional input space | A single neuron as a linear classifier in 2-D: the line z = xw + b = 0, z > 0 and z < 0 bo | `s1-hyperplane-v2.py` → `s1-hyperplane-2d-v2.png` |
| 13 | From a line to a plane to a hyperplane | The same in 3-D: with three inputs the boundary is a plane (v2, no w arrow, z > 0 and z <  | `s1-hyperplane-v2.py` → `s1-hyperplane-3d-v2.png` |
| 14 | Classify = detect = compute a new feature | One neuron read three ways: classify (which side of the line), detect (h high where the pa | `s1-classify-detect-feature.py` → `s1-classify-detect-feature.png` |
| 15 | From neurons to a layer | The single-hidden-layer network with the hidden row boxed: one layer, H_1 neurons | `gen_one_layer.py` → `s1-net-one-layer-simple.png` |
| 16 | Width: how many neurons? | One layer narrower than its input: d = 4 inputs, H_1 = 2 hidden units | `gen_one_layer_width.py` → `s1-net-layer-narrow.png` |
| 17 | Width: more neurons, more features | One layer wider than its input: d = 4 inputs, H_1 = 7 hidden units | `gen_one_layer_width.py` → `s1-net-layer-wide.png` |
| 18 | From a layer to a network | A network with two hidden layers and one identity output unit (simple, v2) | `gen_net_layers_v2.py` → `s1-mlp-two-hidden-v2-simple.png` |
| 19 | The output layer | The same body, three heads | `gen_net_layers.py` → `s1-three-heads.png` |
| 20 | The full forward pass | A network with two hidden layers and one identity output unit (simple, v2) | `gen_net_layers_v2.py` → `s1-mlp-two-hidden-v2-simple.png` |
| 21 | Every layer is a latent representation | Features learned by GoogLeNet, layer by layer: edges, textures, patterns, parts, objects ( | **no script**: external image (GoogLeNet feature visualisation) |
| 22 | Stack them: a hierarchy of representations | A representation at every layer (house style) | `gen_feature_hierarchy.py` → `s1-feature-hierarchy.png` |
| 23 | Stack them: a hierarchy of representations | The same hierarchy for text (house style): tokens, then words, syntax, concepts and meanin | `gen_text_hierarchy.py` → `s1-text-hierarchy.png` |
| 24 | Hierarchy allows for composition and re-composition -> effic | Composition, widening with depth (4, 5, 6, 7 units): edges to shapes to parts to objects w | `s1-composition-v2.py` → `s1-composition-v2.gif` |
| 25 | Hierarchy allows for composition and re-composition -> effic | Text composition, widening with depth (4, 5, 6, 7 units): tokens to phrases to concepts to | `s1-composition-v2.py` → `s1-composition-text-v2.gif` |
| 26 | Go deeper: scale & benign overfitting | s1-compute (new) | `gen_s1_plots.py` → `s1-compute.png` |
| 27 | Big body, small head | The same body, three heads | `gen_net_layers.py` → `s1-three-heads.png` |
| 28 | Collapse, visually | Animation: the two layers' weight matrices multiply into one 4x2 matrix, cell by cell, and | `s2-collapse-matrix-anim.py` → `s2-collapse-matrix.gif` |
| 29 | With the squash: a new column, not a copy | The data table with the neuron's output added as a column: without the squash z is a linea | `s1-new-column-rank.py` → `s1-new-column-rank.png` |
| 30 | The fix: new coordinates, not a cleverer line | s1-xor: XOR in input space and in hidden space | `gen_neuron_xor.py` → `s1-xor.png` |
| 31 | One unit draws one line | s1-linsep: OR, AND(not x1, x2), AND(x1, not x2), recreated | `gen_neuron_xor.py` → `s1-linsep.png` |
| 32 | XOR: no line can split | s1-xor-single: XOR (x1, x2), no single line separates the classes | `gen_xor_single.py` → `s1-xor-single.png` |
| 33 | Go deeper: one layer, many cuts. But, still only straight cu | One, two and three neurons cutting the same 2D data: 2, 4 and 7 regions, each labelled wit | `gen_many_neurons.py` → `s1-many-neurons.png` |
| 34 | Go deeper: one layer, many cuts. But, still only straight cu | The same in 3-D: with three inputs each neuron is a plane; 1, 2 and 3 planes make 2, 4 and | `gen_many_neurons_3d.py` → `s1-many-neurons-3d.png` |
| 35 | Go deeper: what one wide layer can build (steps, bumps, any  | s1-steps-bumps (new) | `gen_s1_plots.py` → `s1-steps-bumps.png` |
| 36 | Go deeper: what one wide layer can build (steps, bumps, any  | Four sigmoid ridges summing to a bump (code version) | `s1-ridges-bump.py` → `s1-ridges-bump.png` |
| 37 | Go deeper (4/5): why depth, if one layer suffices | s1-tent (new) | `gen_s1_plots.py` → `s1-tent.png` |
| 38 | Networks & their shapes | Network and per-layer matrices side by side, each layer's row aligned (combined) | **no script**: earlier render whose script is not kept; see note |
| 39 | One observation, one unit | One artificial neuron; formula as x w + b = z, g(z) = h with underbraced shapes (v5) | `gen_neuron_underbrace_v5.py` → `s1-neuron-v5.png` |
| 40 | One observation, one unit | One observation, one unit (v4): row x_i in, element h_ij out | `s1-matmul-v4.py` → `s1-matmul-v4-1.png` |
| 41 | One observation, one unit | One observation, one unit: the dot product, element by element (animated, v4) | `s1-matmul-v4.py` → `s1-matmul-v4-1-dot.gif` |
| 42 |  |  | `s1-matmul-v4.py` → `s1-matmul-v4-3-full.png` |
| 43 |  |  | `s1-matmul-v4.py` → `s1-matmul-v4-3-batch.gif` |
| 44 |  |  | `s1-net-8-3-5-v2.py` → `s1-net-8-3-5-v2.png` |
| 45 |  |  | `s1-matmul-two-layers-grey.py` → `s1-matmul-two-layers-grey.png` |
| 46 |  |  | `s1-mlp-panel-v2.py` → `s1-mlp-panel-v2.png` |
| 47 |  |  | `gen_one_layer_eq.py` → `s1-net-one-layer-eq.png` |
| 48 |  |  | `s1-matmul-v4.py` → `s1-matmul-v4-2.png` |
| 49 |  |  | `s1-matmul-v4.py` → `s1-matmul-v4-2-scan.gif` |

## S3 v2 · The engine II (training)

| # | Slide / heading | Figure | Script → output |
|---|---|---|---|
| 1 | Location on the map | Map with the training loop in colour (v3: middle column renamed 'spatial data & images') | `s0-workshop-map.py` → `s2-map-loop-v2.png` |
| 2 | What is new: four challenges | s2-loss-landscapes.png | **no script**: earlier render whose script is not kept; see note. A house-style redraw exists: `s2-loss-landscapes.py` |
| 3 | How neural nets learn: the training loop | The training loop as a cycle (code version) | `s2-loop.py` → `s2-loop-cycle.png` |
| 4 | The chain rule: assigning blame, one path at a time | One path through the network | `s2-chain-series.py` → `s2-chain-0-path.png` |
| 5 | The chain rule: assigning blame, one path at a time | The path flattened: x to y-hat | `s2-chain-series.py` → `s2-chain-1-forward.png` |
| 6 | The chain rule: assigning blame, one path at a time | The forward pass to the loss | `s2-chain-series.py` → `s2-chain-2-loss.png` |
| 7 | The chain rule: assigning blame, one path at a time | With the backward pass | `s2-chain-series.py` → `s2-chain-3-backward.png` |
| 8 | The chain for $w_1$ | With the backward pass | `s2-chain-series.py` → `s2-chain-3-backward.png` |
| 9 | The chain for $w_1$ | s2-chain-4a v3: forward numbers, plus w1, w2 and y above their steps | `s2-chain-series.py` → `s2-chain-4a-fwd-numbers-v3.png` |
| 10 | The chain for $w_1$ | s2-chain-4b v2: backward numbers, plus w1, w2 and y above their steps | `s2-chain-series.py` → `s2-chain-4b-bwd-numbers-v2.png` |
| 11 | The chain for $w_1$ | s2-chain-4 v2: the final row, plus w1, w2 and y above their steps | `s2-chain-series.py` → `s2-chain-4-numbers-v2.png` |
| 12 | Go deeper: the chain with numbers | With the worked numbers | `s2-chain-series.py` → `s2-chain-4-numbers.png` |
| 13 | Go deeper: the chain for classification tasks | The same chain: binary classification | `s2-chain-series.py` → `s2-chain-6-binary.png` |
| 14 | Compute once, store, pass backwards | Every factor is already available (v2, no boxes): stored by the forward pass, a weight, or | `s2-chain-series.py` → `s2-chain-5-reuse-v2.png` |
| 15 | Multivariate chain rule: assigning blame, multiple paths at  | s2-two-paths: a reaches f through u and through v (code version) | `s2-paths.py` → `s2-two-paths.png` |
| 16 | Multivariate chain rule: assigning blame, multiple paths at  | Original layout v2: two routes, h-notation and per-layer colours | `s2-paths-v3.py` → `s2-two-paths-v2.png` |
| 17 | Going a layer deeper | s2-four-paths: w reaches f along four paths (code version) | `s2-paths.py` → `s2-four-paths.png` |
| 18 | Going a layer deeper | Original layout v2: four routes from w in layer 0, h-notation and per-layer colours | `s2-paths-v3.py` → `s2-four-paths-v2.png` |
| 19 | Going a layer deeper | s2-eight-paths: w reaches f along eight routes (code version) | `s2-paths-8.py` → `s2-eight-paths.png` |
| 20 | Going a layer deeper | s2-paths-net-8-v2: eight routes from w, house style (h-notation, per-layer colours) | `s2-paths-8.py` → `s2-paths-net-8-v2.png` |
| 21 | Backpropagation: the chain as an algorithm, multiple paths a | s2-four-paths: w reaches f along four paths (code version) | `s2-paths.py` → `s2-four-paths.png` |
| 22 | The gradient: a parameter-shaped vector (!?) | s2-gradient-direction: the loss over two parameters, the gradient uphill and the update do | `s2-gradient-direction.py` → `s2-gradient-direction.png` |
| 23 | The gradient vector, written out | Parameters, gradients, the gradient vector (v3: narrower, centred, P over the top, optimis | `s2-param-shapes-v3.py` → `s2-param-shapes-v3.png` |
| 24 | In practice: mini-batches (SGD) | Full-batch vs mini-batch gradient descent (code version) | `s2-gd-plots.py` → `s2-minibatch.png` |
| 25 | Go deeper: gradient descent in a bowl | Gradient descent on a round and a squashed bowl (code version) | `s2-gd-plots.py` → `s2-gd-bowls.png` |
| 26 | Rinse & repeat | The training loop as a cycle (code version) | `s2-loop.py` → `s2-loop-cycle.png` |
| 27 | Rinse & repeat | The training loop for one example, v2: forward in blue, loss in ochre, backpropagation in  | `s2-loop-v2.py` → `s2-loop-pipeline-v2.png` |
| 28 | Rinse & repeat | Batches, epochs and early stopping: one step per mini-batch, one epoch per pass over the d | `s2-loop-v2.py` → `s2-loop-epochs.png` |
| 29 | The full loop, in PyTorch | The training loop as a cycle (code version) | `s2-loop.py` → `s2-loop-cycle.png` |
| 30 | Where next: the engine is complete | The workshop map as layers (code version) | `s0-workshop-map.py` → `s0-workshop-map.png` |

## S3 · Making it work

| # | Slide / heading | Figure | Script → output |
|---|---|---|---|
| 1 | Location on the Map | Map with the S3 practice cells in colour (v2: middle column renamed 'spatial data & images | `s0-workshop-map.py` → `s3-map-practice.png` |
| 2 | Explanation | Map: in row 1, generalisation and optimisers · init · regularisation highlighted, the rest | `s0-workshop-map.py` → `s3-map-practice.png` |
| 3 | The first thing you look at: the curves | Generated plot from the source | **no script**: earlier render whose script is not kept; see note. A house-style redraw exists: `s3-training-curves.py` |
| 4 | The first thing you look at: the curves | Training and validation loss: underfitting, overfitting, learning rate too high, too low ( | `s3-training-curves.py` → `s3-training-curves.png` |
| 5 | Mini-batches: the size is a knob too | Training loss for batch size 1, 64 and n | **no script**: earlier render whose script is not kept; see note. A house-style redraw exists: `s3-batch-size.py` |
| 6 | Mini-batches: the size is a knob too | Training loss for batch size 1, 64 and n, per update and per epoch (code version) | `s3-batch-size.py` → `s3-batch-size.png` |
| 7 | Vanishing gradients: the sigmoid story | Vanishing and exploding gradients | **no script**: earlier render whose script is not kept; see note. A house-style redraw exists: `s3-vanishing-gradients.py` |
| 8 | Vanishing gradients: the sigmoid story | Vanishing gradients: sigmoid with Xavier init vs ReLU with He init, 20 layers (code versio | `s3-vanishing-gradients.py` → `s3-vanishing-gradients.png` |
| 9 | Residual connections: a preview of S4 and S6 | A residual block | **no script**: earlier render whose script is not kept; see note. A house-style redraw exists: `s3-residual-block.py` |
| 10 | Residual connections: a preview of S4 and S6 | A residual block: h = g(x + F(x)) (code version) | `s3-residual-block.py` → `s3-residual-block.png` |
| 11 | Try it (workshop) | Generated plot from the source | **no script**: earlier render whose script is not kept; see note. A house-style redraw exists: `s3-try-it-curves.py` |
| 12 | Try it (workshop) | Four training runs A to D for the try-it exercise (code version) | `s3-try-it-curves.py` → `s3-try-it-curves.png` |

## S4 v2 · Spatial data: CNNs

| # | Slide / heading | Figure | Script → output |
|---|---|---|---|
| 1 | Location on the Map | Map: the 'spatial data & images' column (CNN, ViT) highlighted, the rest greyed out (v2, c | `s0-workshop-map.py` → `s4-map-spatial.png` |
| 2 | How a computer sees an image | EuroSAT tile Highway_1: a diagonal road through fields, 64 by 64 RGB, shown as the plain i | **no script**: EuroSAT data image (photo, not a drawn figure) |
| 3 | A computer 'sees' numbers in 2D grids: | A satellite tile, an 8 by 8 window of it zoomed in, and the same window as a grid of numbe | `s4-new-figs.py` → `s4-image-numbers.png` |
| 4 | Colour adds a third axis: channels | v2, stacked: the colour tile X, then its three channels as a stack of sheets, R in front,  | `s4-image-channels-stacked.py` → `s4-image-channels-stacked.png` |
| 5 | Flattening: an image becomes one row | v4: the tile X (3 x 64 x 64) flattened into one row titled 'one row: 1 x d'; each channel  | `s4-tile-to-row-v4.py` → `s4-tile-to-row-v4.png` |
| 6 | Flattening: an image becomes one row | v3: four EuroSAT tiles flattened into the rows of X, titled 'input matrix: N x d'; under X | `s4-tiles-to-matrix-v3.py` → `s4-tiles-to-matrix-v3.png` |
| 7 | In spatial data, arrangement matters | s4-tabular-only-v3: one table row, and the same row with its columns reordered: equal | `s4-tabular-vs-spatial-v3.py` → `s4-tabular-only-v3.png` |
| 8 | In spatial data, arrangement matters | s4-spatial-only-v3: a 16 by 16 image window, and the same pixels reordered: not equal | `s4-tabular-vs-spatial-v3.py` → `s4-spatial-only-v3.png` |
| 9 | Objects are patterns across neighbouring cells | A satellite tile, an 8 by 8 window of it zoomed in, and the same window as a grid of numbe | `s4-new-figs.py` → `s4-image-numbers.png` |
| 10 | PROBLEM #1: MLPs flatten neighbourhoods 🦖 | The tile, and the same pixels shuffled by one fixed permutation | `s4-new-figs.py` → `s4-shuffled-pair.png` |
| 11 | PROBLEM #2: One dense layer costs billions of weights | v4: as v3, with the dashed lines from the flattened row up into the input layer drawn in b | `s4-tile-to-dense-v4.py` → `s4-tile-to-dense-v4.png` |
| 12 | PROBLEM #2: One dense layer costs billions of weights | v5: as v4, but the input layer is 60 small nodes spread along the flattened row, each fed  | `s4-tile-to-dense-v5.py` → `s4-tile-to-dense-v5.png` |
| 13 | The Solution? Think local, act globally! | v3. Left, 'dense layer: one unit': every pixel wired to one unit by its own blue weight; b | `s4-dense-vs-local-v3.py` → `s4-dense-vs-local-v3.png` |
| 14 | High Level | LeNet architecture, from the companion notes: a 28 by 28 image; convolution gives 6 featur | **no script**: crop from the companion notes (external figure, not code) |
| 15 | What the layers learn | What units in successive layers of a trained image network (GoogLeNet) respond to, from ed | **no script**: external image (GoogLeNet feature visualisation) |
| 16 | What the layers learn | A grid of feature visualisations from early to late layers: edges, textures, patterns, par | **no script**: crop from the companion notes (external figure, not code) |
| 17 | Explanation | cnn-features.jpg | **no script**: external image (GoogLeNet feature visualisation) |
| 18 | Go deeper: how these pictures are made, and what they show | The tile goes through a CNN to four last-layer feature maps A_k, each multiplied by a weig | `s4-web-gradcam.py` → `s4-web-gradcam.png` |
| 19 | Go deeper: how these pictures are made, and what they show | Optimisation objectives for feature visualisation: a single neuron, a channel, a layer, a  | **no script**: crop from the companion notes (external figure, not code) |
| 20 | Go deeper: how these pictures are made, and what they show | Units from successive GoogLeNet layers, each shown as an optimised image next to dataset p | **no script**: crop from the companion notes (external figure, not code) |
| 21 | Go deeper: how these pictures are made, and what they show | A grid of feature visualisations from early to late layers: edges, textures, patterns, par | **no script**: crop from the companion notes (external figure, not code) |
| 22 | The road ahead: a convolutional layer, end to end - in theor | s4-kernel-tensor-v2: same figure labelled with the roadmap terms: channel, input channels, | `s4-kernel-tensor-v2.py` → `s4-kernel-tensor-v2.png` |
| 23 | One window, one number | s4-multiply-sum-v2: window of X (grey) times kernel W on the blue-white-red scale (-1 colu | `s4-multiply-sum-v2.py` → `s4-multiply-sum-v2.png` |
| 24 | Go deeper: one window = one dense unit (and how libraries co | The same window and template flattened into two rows of nine numbers; multiplied position  | `s4-dot-product-figs.py` → `s4-dot-product.png` |
| 25 | A kernel is a template | v5: the kernel W on the far left, then a dot sign, then the three 3 by 3 windows of X in t | `s4-template-score-v5.py` → `s4-template-score-v5.png` |
| 26 | Slide the template over the image | v11: the vertical-line kernel sliding over the 7 by 7 image; kernel and pre-activation map | `s4-kernel-slide-v11.py` → `s4-kernel-slide-v11.gif` |
| 27 | Slide the template over the image | v11 last frame: kernel +2 column red, -1 columns blue; pre-activation map Z: +6 column red | `s4-kernel-slide-v11.py` → `s4-kernel-slide-v11.png` |
| 28 | The output is a map of where the pattern is 🗺️ | Screenshot 2026-10-29 at 16.39.36.png | **no script**: screenshot pasted into the doc |
| 29 | The output is a map of where the pattern is 🗺️ | v4: the edge kernel and its 8 by 8 pre-activation map Z on one blue-white-red scale: +3 ba | `s4-edge-kernel-v4.py` → `s4-edge-kernel-v4.png` |
| 30 | The output is a map of where the pattern is 🗺️ | s4-window-to-map-v2: the EuroSAT tile in grey with one 3 by 3 window outlined in gold, lin | `s4-window-to-map-v2.py` → `s4-window-to-map-v2.png` |
| 31 | The output is a map of where the pattern is 🗺️ | v4: the tile and two 7 by 7 diagonal kernels on the blue-white-red scale; pre-activation m | `s4-template-tile-v4.py` → `s4-template-tile-v4.png` |
| 32 | Try it: what does each kernel detect? | Five 3x3 kernels labelled A to E (code version) | `s4-five-kernels.py` → `s4-five-kernels.png` |
| 33 | Try it: what does each kernel detect? | Each kernel applied to a photo | **no script**: earlier render whose script is not kept; see note |
| 34 | Go deeper: kernels you can write by hand | Five 3 by 3 kernels written out (identity, blur, sharpen, outline, emboss), each above wha | `s4-web-kernel-gallery.py` → `s4-web-kernel-gallery.png` |
| 35 | More channels in: RGB(+) | v2, stacked: the colour tile X, then its three channels as a stack of sheets, R in front,  | `s4-image-channels-stacked.py` → `s4-image-channels-stacked.png` |
| 36 | One kernel reads every input channel at once | s4-multichannel-xcorr-rgb-v4: the one-kernel figure with clearly different kernel slices ( | `s4-multichannel-anim-v2.py` → `s4-multichannel-anim-v2-5.png` |
| 37 | One kernel reads every input channel at once | s4-multichannel-anim-v2: the animation on the new, clearly different kernel slices; the ou | `s4-multichannel-anim-v2.py` → `s4-multichannel-anim-v2.gif` |
| 38 | Many kernels → many feature maps (many output channels) | s4-channels-in-out-rgb-v6: three channels in, two kernels out, with W1's slices now clearl | `s4-channels-4x4-v3.py` → `s4-channels-in-out-rgb-v6.png` |
| 39 | Padding | s4-no-padding: the same 5 by 5 image X and vertical-line kernel as the padding figure, wit | `s4-no-padding.py` → `s4-no-padding.png` |
| 40 | (Zero) padding | s4-padding-v3: a 5 by 5 image X padded with one ring of zeros to 7 by 7, star a 3 by 3 ker | `s4-padding-v3.py` → `s4-padding-v3.png` |
| 41 | Stride | s4-stride-v4-s1: stride 1: the 3 by 3 kernel moves one pixel at a time over the 7 by 7 ima | `s4-stride-v4.py` → `s4-stride-v4-s1.png` |
| 42 | Stride | s4-stride-v4-s2: stride 2: the kernel jumps two pixels, giving a 3 by 3 map Z; no key | `s4-stride-v4.py` → `s4-stride-v4-s2.png` |
| 43 | Stride | s4-stride-v4-s3: stride 3: the kernel jumps three pixels, giving a 2 by 2 map Z; the last  | `s4-stride-v4.py` → `s4-stride-v4-s3.png` |
| 44 | A convolution is still a layer: bias and activation | One artificial neuron (simple, new style, coloured equations) | `gen_neuron_v2.py` → `s1-neuron-simple.png` |
| 45 | A convolution is still a layer: bias and activation | s1-neuron-simple-sumfocus: only the weighted sum highlighted: inputs, blue weights, Sigma  | `gen_neuron_sumfocus.py` → `s1-neuron-simple-sumfocus.png` |
| 46 | A convolution is still a layer: bias and activation | s1-neuron-simple-zfocus: now with the bias: inputs, weights, + b, Sigma, z and z = xw + b  | `gen_neuron_zfocus.py` → `s1-neuron-simple-zfocus.png` |
| 47 | A convolution is still a layer: bias and activation | s1-neuron-simple-hfocus: the complement: inputs, weights, bias, Sigma and z = xw + b greye | `gen_neuron_hfocus.py` → `s1-neuron-simple-hfocus.png` |
| 48 | Each window position is a neuron, wired locally | v3. Left, 'dense layer: one unit': every pixel wired to one unit by its own blue weight; b | `s4-dense-vs-local-v3.py` → `s4-dense-vs-local-v3.png` |
| 49 | The same idea, unrolled in 1D | s4-units-fc-v5: fully connected layer, 7 inputs to 4 ReLU units: 28 blue edges, thickness  | `s4-units-fc-v5.py` → `s4-units-fc-v5.png` |
| 50 | The same idea, unrolled in 1D | s4-units-conv-v8: convolutional layer, 6 inputs to 4 units (matching the FC figure's 4 uni | `s4-units-conv-v8.py` → `s4-units-conv-v8.png` |
| 51 | The same idea, unrolled in 1D | s4-units-conv-v8-anim: click-through, one position at a time (h1 to h4) with the other uni | `s4-units-conv-v8.py` → `s4-units-conv-v8-anim.gif` |
| 52 | Viewed as a neuron: one window across all input channels | s4-conv-unit-3d: one conv unit on a colour input: a 3 by 3 window through the R, G and B c | `s4-conv-unit-3d.py` → `s4-conv-unit-3d.png` |
| 53 | Viewed as a neuron: one window across all input channels | s4-conv-unit-3d-slide: the 3D conv unit animated: the gold 3 by 3 window, through all thre | `s4-conv-unit-3d-slide.py` → `s4-conv-unit-3d-slide.gif` |
| 54 | From pre-activation to activation | Combined, with underbraces: the same two rows; one brace under inputs, weights, Sigma and  | `s4-fc-vs-conv-unit.py` → `s4-fc-vs-conv-unit-braces.png` |
| 55 | The whole picture (almost) | s4-conv-neuron-maps-v4: a 5 by 5 black-and-white image X with one vertical line in the mid | `s4-conv-neuron-maps-v4.py` → `s4-conv-neuron-maps-v4.png` |
| 56 | The whole picture (actual): many kernels → many activation m | s4-channels-e2e-line-v4: as v3 with one more stage per kernel: after X star W_o, a stack o | `s4-channels-e2e-line-v4.py` → `s4-channels-e2e-line-v4.png` |
| 57 | The post-convolution representation | s4-repr-vector-vs-maps-v3: as v2, but the stack is spread sideways to span exactly the wid | `s4-repr-vector-vs-maps-v3.py` → `s4-repr-vector-vs-maps-v3.png` |
| 58 | In code: 3 lines | s4-channels-e2e-line-v4: as v3 with one more stage per kernel: after X star W_o, a stack o | `s4-channels-e2e-line-v4.py` → `s4-channels-e2e-line-v4.png` |
| 59 | Each feature map becomes the next layer's input channels | s4-channels-in-out-rgb-v6: three channels in, two kernels out, with W1's slices now clearl | `s4-channels-4x4-v3.py` → `s4-channels-in-out-rgb-v6.png` |
| 60 | Each feature map becomes the next layer's input channels | s4-channels-second-layer-v5: the next layer on the new numbers: input H(1) from the update | `s4-channels-4x4-v3.py` → `s4-channels-second-layer-v5.png` |
| 61 | Receptive field: each layer sees more of the image | s4-receptive-field-3d: the receptive field in 2D, as four stacked sheets in perspective (s | `s4-receptive-field-3d.py` → `s4-receptive-field-3d.png` |
| 62 | Feature hierarchy: patterns of patterns | A grid of feature visualisations from early to late layers: edges, textures, patterns, par | **no script**: crop from the companion notes (external figure, not code) |
| 63 | III: Pooling: From where to whether | LeNet architecture, from the companion notes: a 28 by 28 image; convolution gives 6 featur | **no script**: crop from the companion notes (external figure, not code) |
| 64 | Pooling's operations & types | s4-pool-max: 2 by 2 max pooling with stride 2: a 4 by 4 map in four coloured windows becom | `s4-pool-types.py` → `s4-pool-max.png` |
| 65 | Pooling's operations & types | s4-pool-avg: 2 by 2 average pooling with stride 2 on the same 4 by 4 map: each output cell | `s4-pool-types.py` → `s4-pool-avg.png` |
| 66 | Pooling's operations & types | s4-pool-global: global average pooling on the same 4 by 4 map: the whole map in one gold w | `s4-pool-types.py` → `s4-pool-global.png` |
| 67 | Why pool? | v4, as v3 with the shift made obvious: in H-prime the old position of the shape is a blue  | `s4-pool-invariance-v4.py` → `s4-pool-invariance-v4.png` |
| 68 | Features move with the object; the answer does not | The same object in two positions: the feature map moves with it, the global max stays 3 | `s4-new-figs.py` → `s4-shift-demo.png` |
| 69 | From position-aware features to a position-free answer | LeNet architecture, from the companion notes: a 28 by 28 image; convolution gives 6 featur | **no script**: crop from the companion notes (external figure, not code) |
| 70 | SmallCNN (a toy example) | v2, SmallCNN in the same style as the LeNet figure: stacks of feature maps with one gold w | `s4-smallcnn-arch3d.py` → `s4-smallcnn-arch3d.png` |
| 71 | Why go deeper? | ImageNet top-5 error by year and depth, 2011 to 2015 (code version) | `s4-imagenet-error.py` → `s4-imagenet-error.png` |
| 72 | LeNet: Can a network learn its own features from pixels? | LeNet: a 28 by 28 digit, a convolution to six 28 by 28 feature maps, pooling to 14 by 14,  | **no script**: crop from the companion notes (external figure, not code) |
| 73 | AlexNet: does it work on real photos, at scale? | AlexNet drawn as stacks of feature maps: 3 by 224 by 224 input, conv 11 by 11 stride 4 to  | `s4_arch3d.py` → `s4-arch3d-alexnet.png` |
| 74 | VGG: does depth help? | VGG-16 drawn as stacks of feature maps: five blocks of two or three 3 by 3 convolutions, e | `s4_arch3d.py` → `s4-arch3d-vgg.png` |
| 75 | Go deeper: the VGG block, and Inception | A VGG block: several 3 by 3 convolutions with padding 1, then one 2 by 2 max-pool with str | **no script**: crop from the companion notes (external figure, not code) |
| 76 | Go deeper: the VGG block, and Inception | An Inception block | **no script**: earlier render whose script is not kept; see note. A house-style redraw exists: `s4-inception.py` |
| 77 | ResNet: how do we go deeper than 20 layers? | ResNet-18 drawn as stacks of feature maps: input, conv 7 by 7 to 64 by 112 by 112, pool to | `s4_arch3d.py` → `s4-arch3d-resnet.png` |
| 78 | ResNet: how do we go deeper than 20 layers? | ResNet block schematic, x + F(x) (code version) | `s4_arch_minis.py` → `s4-arch-resnet.png` |
| 79 | Go deeper: the wall in pictures | VGG-19, a plain 34-layer network and its residual twin | **no script**: earlier render whose script is not kept; see note. A house-style redraw exists: `s4-vgg-plain-resnet.py` |
| 80 | The Vision Transformer (ViT): do we need the convolution at  | ViT on the satellite tile: the tile cut into 9 patches, each mapped by a shared W to a tok | `s4-vit-v2.py` → `s4-vit-v2.png` |

## S4 bonus · Residual connections

| # | Slide / heading | Figure | Script → output |
|---|---|---|---|
| 1 |  |  | **no script**: earlier render whose script is not kept; see note. A house-style redraw exists: `s3-residual-block.py` |
| 2 |  |  | **no script**: crop from the companion notes (external figure, not code) |
| 3 |  |  | **no script**: crop from the companion notes (external figure, not code) |
