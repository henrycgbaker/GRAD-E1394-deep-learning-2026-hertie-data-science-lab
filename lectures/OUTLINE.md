# Course outline — every session and slide title (for cross-references)

## Intro & Outline
- Purpose of this workshop
- Contents
- The workshop map
- The End

## S1 · What Is Deep Learning?
- Location on the map
- Learning objectives
    - objective: **Place Deep Learning inside Machine Learning and data science**, and say what is new: feature extraction, hierarchical representation learning
    - objective: **Read a deep network as a composite function**, each layer re-describing the one before
    - objective: **Recognise the main architectures** (CNN, RNN/LSTM, U-Net, GNN, transformer) and the kind of data each is built for
    - objective: **Consider a framework for evaluating when DL is the right tool** for an analysis/thesis, and when a simpler model wins
- Contents
### A · From Machine Learning to Deep Learning
- The 101
### B · What Is New: Features Are Also Learned
- Feature learning moves *inside* the model
- Getting formal: a *linear model* on a *learned feature map*
- Classical ML vs DL (reference table)
### C · A Visit to the Architecture Zoo 🦒🏛️🐅
### D · Deep Learning in Public Policy & Analysis
- DL Frees us from Tabular Prison ⛓️‍👮‍♂️
- To deep learn, or not to deep learn
- Always start from a baseline
- Try it
- The End

## S2 · The Engine I: Inference
- Location on the map
- Learning objectives
    - objective: **Explain what one neuron computes** (weighted sum, bias, activation), and read it as a linear classifier or as logistic regression
    - objective: **Choose the output layer for the task**, and explain why networks need non-linear activations
    - objective: **Tell the body (feature extractor) from the head (predictor)**, and read each layer as a new representation of the input
    - objective: **Trace a forward pass through an MLP**: as a network diagram; as equations; as matrix algebra; in code.
    - objective: **Build an MLP in PyTorch:** using `nn.Sequential`
- Notation
- Contents
### A · The Forward Pass
- DL's humble workhorse: the Multi-Layer Perceptron (MLP)
- A neuron
- The workhorse's workhorse: a neuron
- Which squish? Two Activations
- Explore: one neuron
- Three readings of a neuron
- A neuron is a *regression*
- A neuron is a *linear classifier*
- Classify = detect = *compute a new feature*
- A layer
- From neurons to a layer
- A network
- From a layer to a network
- The output layer
- Try it
- The full forward pass
### B · What Depth Builds: Complexity of Learned Representations
- Every layer is a latent representation
- Stack Layers
- Big body, small head
### C · Non-Linearity: Why the Stack Doesn't Collapse
- Without the squash: collapse!
- Without the squash: a copy, not a new column
- With the squash: a new column, not a copy
- What the bend buys: solving XOR
### D · Neural Nets as Matrix Multiplication
- Contents
- Networks & their shapes
- One observation, one unit
- One observation, all units in the layer
- A batch ($n$ observations), all the units in the layer
- A batch moving through multiple layers
- The final picture
- [Final bonus] Counting parameters
- Recap: the engine, so far
- The End

## S3 · The Engine II: Training
- Location on the map
- Learning objectives
    - objective: **Why a network needs its own training loop** rather than a closed-form `.fit()`
    - objective: **The choice of loss** for a task (MSE, binary or multi-class cross-entropy) - or lack thereof!
    - objective: **How backprop assigns blame** to weights, and is implemented by autograd
    - objective: **The update as a small step** against the gradient, sized by the learning rate
    - objective: **A generic four-line PyTorch loop** as our training engine
- Contents
### A · Why Training Is Now Hard
- Opening up `.fit()` → our training loop
- How neural nets learn: the training loop
### B · The Loss
- One number that says *how wrong we are*
### C · The Backward Pass
- Contents
- One path
- **The chain rule**: assigning blame - *one path at a time*
- **Backpropagation**: the chain as an algorithm - *one path at a time*
- Many paths
- **Multivariate chain rule**: assigning blame - *multiple paths at a time*
- **Backpropagation**: the chain as an algorithm - *multiple paths at a time*
- The gradient $\nabla_\theta\mathcal{L}$
- **The gradient**: a parameter-shaped vector (!?)
- **Autograd**: you write forward, framework writes backward
### D · The Update
- A small step downhill
- Explore: the learning rate
- A small step downhill
### E · The Loop
- Rinse & repeat
- The loop, in PyTorch
- Where next: the engine is complete!
- The End

## S4 · Spatial Data: CNNs (CompVision)
- Location on the map
- Learning objectives
    - objective: **What makes data spatial:** $H, W$ grids, local feature dependency, position
    - objective: **Limits of our raw engine:** why an MLP on raw pixels is a bad idea; why inductive bias
    - objective: **The three assumptions a convolution builds in:** locality, stationarity, equivariance
    - objective: **The four args any `torch.nn.Conv2d` call takes:** kernel, stride, padding, channels
    - objective: **How image data moves** through a CNN's forward pass
    - objective: **The theoretical gains** made in the progression from LeNet, VGG, ResNet and ViT
- Contents
### A · The Problem: Spatial Data Break Our Engine
- How a computer sees an image
- In PyTorch, *batch* is an additional tensor dimension
- Images as spatial data
- Vectorisation: an image becomes a row
- In spatial data *arrangement* matters
- Objects are patterns across neighbouring cells
- Problem #1 · MLPs flatten neighbourhoods 🦖
- Problem #2 · One dense layer costs *billions* of weights 💰
- The Solution? Think local, act globally
### B · The Big Picture: What a CNN Does
- High Level
- Mid Level
- ...and back to High Level
- What the layers learn
- Why this beats the MLP
- The three core operations inside a CNN
### C · Unpacking These Three Operations
### C.1 · **Detection**
- The road ahead: a convolutional layer, end to end - *in PyTorch*
- The road ahead: a convolutional layer, end to end - *in theory*
- Convolutions 101
- One window, one number
- A kernel is a template
- Slide the template over the image
- The output is a map of *where the pattern is 🗺️*
- Examples of hand coded kernels
- Explore: a convolution
- Channels
- Padding
- A convolution is still a layer
- A convolution is still a layer: bias and activation
- Each window position is a neuron, *wired locally*
- The whole picture
- The whole picture (almost)
- The whole picture (actual):
- Representations in MLPs vs CNNs
- Who picks the numbers?
### C.2 · **Stacking**
- From one layer to many
- This gives us this over-used feature hierarchy slide 🥱
- Receptive field: each layer sees more of the image
### C.3 · **Pooling**
- CNN's second layer type: pooling layers.
- Pooling's operations & types
- Why pool?
### D · The Whole CNN
- Reference · CNN design checklist
- SmallCNN (a toy example)
### E · Depth in CNNs
- Why go deeper?
- CNN's hall of fame
- **Where next:** a different inductive bias
- The End

## S4 Bonus · Residual Connections
- The empirical problem
- ResNet: learn the change, not the whole map

## S5 · Sequence Data & Language Modelling
- Location on the map
- Learning objectives
- Contents
### A · Sequence Data: Text as a Sequence
- Sequence data
- What makes a sequence different
- How a computer reads text
- Tokens and observations
- Splitting text sequences: batching & context windows
### B · Language Modelling: Plot Twist 🫨🫪🤯
- Language modelling as multi-class classification
- What you can do with a (pre)trained LM (& sequence data more generally)
- The destination
- The End

## S6 · Recurrence: RNNs
- Location on the map
- Learning objectives
    - objective: **What makes data sequential:** any length, order matters, far-apart dependencies; why an MLP on a raw sequence is a bad idea
    - objective: **The recurrent layer:** one dense layer applied at every step to the new token *and* the previous state; its weights $W_{xh}, W_{hh}, b_h$ and their shapes
    - objective: **One body, many heads:** one output per sequence, per position, or a new sequence (next-token training, the generation loop, encoder-decoder)
    - objective: **The limits of recurrence:** long path, fixed-size state, sequential compute; what gating patches and what attention removes
- Contents
### A · The Problem: Sequences Break Our Engine
- Sequence data
- How a computer sees text
- What makes a sequence different
- Problem #1 · An MLP fixes the length 📏
- Problem #2 · Every position needs its own weights 💰
- The limits of fixed-length tricks (... and a caveat)
- The Solution? Read in order, reuse, remember
### B · The Big Picture: Where Day 2 Is Going
- The destination
- Why start with recurrence?
- The recurrent idea
- Why this beats the MLP
### C · The Recurrent Layer
- Still a neuron
- A recurrent unit is still a neuron
- A recurrent layer
- One step, in numbers
- One step as matrix multiplication
- The hidden state
- Shapes & PyTorch
### D · The Whole Model
- What you can ask of a sequence
- Next-token prediction
- Generating a new sequence
- Read, then write
- The encoder-decoder, run
- Training vs generating
- The Bottleneck: one vector to rule them all
- The representation
### E · The Limits of Recurrence
- Three limits
- Backprop through time (BPTT)... and its problems
- Vanishing and exploding gradients
- 20 years of fixes... and why they were not enough
- Where recurrence is still the right tool
- Where next
- The End

## S7 · Transformers I: Attention
- Location on the map
- Learning objectives
    - objective: **Why attention:** the three limits of recurrence it removes: long path, fixed-size state, sequential compute
    - objective: **Scaled dot-product attention:** score (query · key), softmax, weighted average of values; for one token, then for every token as two matrix products, with their shapes
    - objective: **One operation, three variants:** self, causal and cross attention differ only in where $Q$, $K$, $V$ come from and who may look at whom
    - objective: **What attention assumes, buys and costs:** one hop between any two positions, fully parallel; blind to order, quadratic in length
- Contents
### A · The Problem: Recurrence Hits Three Walls
- Three limits of recurrence
### B · The Big Picture: Same Pipeline, a New Box
- Where attention sits
- A summary made for you, or one you make
### C · Attention, Unpacked
- One token's view
- Scaled dot-product attention
- Why three roles?
- Every token at once
### D · Three Variants, One Operation
- Self, causal, cross
- Causal attention
- Cross-attention
### E · What Attention Assumes, Buys and Costs
- What attention assumes
- Attention is order-blind
- The quadratic cost
- Where next
- The End

## S8 · Transformers II: The Architecture
- Location on the map
- One architecture, two sessions
- Learning objectives
    - objective: **Draw the transformer block** and say what each piece is for: multi-head attention, residual stream, layer norm, MLP
    - objective: **Trace a text through the whole model with its shapes:** subword tokens, ids, padding and mask, embedding + position, $N$ blocks, head
    - objective: **Tell the three families apart** by who may see what and how each is pretrained (masked token vs next token)
    - objective: **Use a pretrained encoder** for a thesis task (fine-tune a head, or take its embeddings), and name what a transformer costs ($n^2$, data)
- Contents
### A · The Block
- Where S7 left us
- One attention layer is not yet a model
- The transformer block
- Multi-head attention
- Inside the block
- Stacking blocks
- The transformer block, in PyTorch
### B · The Whole Model
- A note on code, libraries & implementation
- Tokenise
- Embed
- Padding & attention masks
- Position
- The head
- The whole model, end to end
### C · Who May See What
- Three model types, one architecture
- Encoder or decoder
- The third family
### D · Training
- Pre-training: the data is the label
- Three things called a mask
- Two stages: pretraining, then fine-tuning
- Three families, one table
### E · Using a Pretrained Encoder
- Fine-tune
- Embeddings
- What the heads learn, and what they do not tell you
### F · Beyond Sequences, and Limits
- Images are sequences too
- Limits
- How one attention layer becomes a model
- The End

## S9 · LLMs I: The Model
- Location on the map
- Learning objectives
    - objective: **Say what an LLM is:** Day 2's parts assembled (decoder, next-token objective) at scale, then post-trained; read the scale numbers on a model card
    - objective: **Describe how one is made:** pretraining, supervised fine-tuning, preference tuning; what each loss scores; what a base, an instruction-tuned and a chat model each do with the same prompt
    - objective: **Trace how it writes:** the generation loop; temperature, top-$k$ and top-$p$; the context window
    - objective: **Explain in-context learning:** why examples in the prompt change the answer without changing a weight
    - objective: **Place two recent directions:** reasoning models; images as tokens
    - objective: **Name the ways it fails**, and the mechanism behind each: hallucination, cut-off, memorisation, bias, sensitivity to wording
- Contents
### A · From Transformer to LLM
- What an LLM is
- How large is large?
### B · How an LLM Is Made
- Three stages, one model
- Stage 1 · Pretraining
- Pretraining
- Stage 2 · Supervised fine-tuning
- Supervised fine-tuning
- Stage 3 · Preference tuning
- Preference tuning
- What comes out
- What "aligned" means - and does not
### C · How It Writes
- The generation loop
- Choosing the token
- A chat is one long sequence
- The context window
### D · Learning from the Prompt
- In-context learning
### E · Recent Directions
- Reasoning models
- Multimodal input
### F · Where It Fails
- Hallucination
- What the weights hold
- Bias
- Sensitivity to wording
- What S10 does about it
- The End

## S10 · LLMs II: In Use
- Location on the map
- Learning objectives
    - objective: **Choose an option for a thesis task:** prompt, embed + classical model, fine-tune a small encoder, retrieve, or fine-tune an LLM, by asking what the model is missing
    - objective: **Write a prompt as a method:** a specification with structured output, pinned, logged and never tuned on the test set
    - objective: **Evaluate an LLM's output as a measurement:** held-out hand labels, macro-F1, Cohen's $\kappa$ against the human ceiling, a bootstrap interval; and say what changes when the output is free text
    - objective: **Explain the mechanism** of retrieval (embed, retrieve, paste), LoRA (a low-rank update on frozen weights) and the tool loop, and where each breaks
- Contents
### A · The Decision, Previewed
- A model that fails in known ways
- Our running example: coding policy text
- Five options, one question: what is missing?
- Where each option acts on the pipeline
- The rule: start cheap, measure, move only when it says so
### B · Prompting as a Method
- Prompting as a method
- Structured output
- Reproducibility hygiene
- Prompt iteration is training
### C · Evaluation
- Evaluate it like any classifier
- Cohen's κ: agreement beyond chance
- The ceiling is human agreement, not 1.0
- How sure is that number? The bootstrap
- When the output is text
- LLM-as-judge, and its limits
- Validate, validate, validate
### D · Retrieval
- RAG: give the model the documents
- Hybrid retrieval
- RAG: what it fixes and what it does not
### E · Fine-Tuning
- Fine-tuning: full versus parameter-efficient
- LoRA: a low-rank update on frozen weights
- What you need to run it
### F · Tools and Agents, Honestly
- Tool calling and agents, honestly
### G · The Decision, Revisited
- The accuracy ladder: zero-shot → few-shot → fine-tuned
- The decision, revisited
- Try it: three thesis designs
- So: how do you use an LLM as a method you can defend?
- The End
