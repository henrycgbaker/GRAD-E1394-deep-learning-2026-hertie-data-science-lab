# Course outline — every block and slide title (for cross-references)


## 01 · Orientation and the Map
- Where we are on the map
- Learning objectives
    - objective: understand what this workshop's structure and goals (and what it is not)
    - objective: understand how DL relates to ML; how it builds on top of classic ML, how its practice differs
    - objective: place your own thesis within that structure (at least provisionally!)
- Why a workshop, and what it is for
- You arrive knowing more than you think
- Two days, nine blocks
- Three tiers, explicitly linked
- Logistics
- The map
- The map, as one picture
- Row one — the loop everything shares
- Row two — architectures as inductive biases
- Row three — the practice layer
- What Deep Learning is for in public policy and social science
- What you will not be able to do after two days — and where to go
- Try it [workshop]
- Where this sits

## 02 · Recap and What's Different
- Where we are on the map
- Learning objectives
    - objective: state the supervised learning setup — data, model, loss, gradient descent, generalisation — in the notation we use all weekend
    - objective: say in one sentence what an MLP is (a learned feature map, composed) and what backprop is (the chain rule, done for you)
    - objective: explain what makes Deep Learning different: **representation learning** and **scale**, and what the universal approximation theorem does *not* promise
    - objective: decide, for a thesis-shaped problem, whether Deep Learning is even the right tool
- What you know, 1 — the supervised setup
- What you know, 2 — gradient descent, by hand
- What you know, 3 — the loss you minimise is not the loss you care about
- What you know, 4 — the perceptron, XOR, and the hidden layer
- What you know, 5 — the MLP: $\phi$ learned instead of chosen
- What you know, 6 — training it: backprop and autograd
- What you know, 7 — the PyTorch loop and your MNIST CNN
- That was the recap. Now the question
- Different, 1 — features learned, not engineered
- Different, 1 — a representation at every layer
- Different, 2 — scale
- Different, 2 — why does scale not just overfit?
- Different, 3 — the universal approximation theorem, stated once
- Different, 3 — what the theorem does *not* say
- Different, 4 — why depth, if one layer suffices?
- Architecture is the assumption you make about the data
- When is Deep Learning the right tool?
- What has *not* changed
- Live demo — `02_from-ml-to-dl.ipynb` [notebook]
- Try it [workshop]
- Where this sits

## 03 · The Training Loop and Backprop
- Where we are on the map
- Learning objectives
    - objective: draw the training loop — **forward, loss, backward, update** — and say what each step computes
    - objective: explain what backpropagation *is* (the chain rule, run right-to-left) and why it is cheap
    - objective: read a PyTorch training loop and point to each of the four steps
    - objective: say what `loss.backward()` does and what `optimizer.step()` does
- You have already done this once
- The loop
- Step 1 — forward: the model is a composition
- Step 2 — loss: one number that says how wrong we are
- Step 3 — backward: credit assignment
- The chain rule, on the smallest network that has a hidden layer
- From one path to a whole layer
- Autograd: you write the forward pass, the framework writes the backward pass
- Step 4 — update: the optimiser
- The loop, in PyTorch
- Live demo — `03_training-loop-and-backprop.ipynb` [notebook]
- Try it [workshop]
- Where this sits

## 04 · Making Training Work
- Where we are on the map
- Learning objectives
    - objective: read a training/validation curve, name what is wrong, and say what to change
    - objective: say what Adam adds to SGD, what a learning-rate schedule is for, and which defaults to start from
    - objective: explain why gradients vanish in deep sigmoid networks and name the four modern fixes
    - objective: start every model from a written **default recipe** and debug it in a fixed order
- The loop runs. The model is bad. Now what?
- The first thing you look at: the curves
- What to do for each picture
- The split, and the one rule
- Early stopping is the real regulariser
- Mini-batches: the size is a knob too
- Optimisers: SGD → momentum → Adam
- Which optimiser, and when to change the default
- Learning-rate schedules

## ... inside the loop, after optimizer.step():
- Initialisation: where you start matters
- Vanishing gradients: the sigmoid story
- The four fixes — and the dead ReLU from block 03
- Batch norm and layer norm
- Residual connections: a preview of blocks 05 and 07
- Regularisation: the honest list
- Hyperparameter search: what matters, in order
- The default recipe
- Debugging, in a fixed order
- Live demo — `04_making-training-work.ipynb` [notebook]
- Try it [workshop]
- Where this sits

## 05 · CNNs and Vision
- Where we are on the map
- Learning objectives
    - objective: say why an MLP on raw pixels is hopeless, and name the three assumptions a convolution builds in — and what they buy
    - objective: read a convolutional layer (kernel, stride, padding, channels) and compute its output shape and parameter count
    - objective: place LeNet, VGG, ResNet and ViT on one line and say what each added — and why residual connections train
    - objective: set up transfer learning on an image dataset: freeze vs fine-tune, augmentation, class imbalance
- Convolution, in one slide — you built this in ML Lab 11
- An MLP on pixels is hopeless
- What a convolution assumes — and what it buys
- Equivariance in, invariance out
- The mechanics you need to read code and papers
- Reading a CNN in code
- The architecture story, as a map
- ResNet — why residual connections matter
- And then the convolution was dropped: ViT
- Transfer learning is the default workflow
- Freeze what? Feature extraction vs fine-tuning
- In code: a pretrained backbone, a new head

## to fine-tune instead: unfreeze model.layer4 (or everything) and use lr=1e-4
- Your data: augmentation and imbalance
- Labels are the science
- What a vision thesis could look like
- The same model, the other way round
- Not in this workshop: detection and segmentation
- The second half: transfer learning, end to end — `day-1-transfer-learning.ipynb` [notebook] (no slides; own-time practice in `05_cnns-and-vision.ipynb`)
- Try it [workshop]
- Where this sits

## S5 · Sequence Data: RNNs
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

## S6 · Transformers I: Attention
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

## S7 · Transformers II: The Model
- Location on the map
- One architecture, two sessions
- Learning objectives
    - objective: **Draw the transformer block** and say what each piece is for: multi-head attention, residual stream, layer norm, MLP
    - objective: **Trace a text through the whole model with its shapes:** subword tokens, ids, padding and mask, embedding + position, $N$ blocks, head
    - objective: **Tell the three families apart** by who may see what and how each is pretrained (masked token vs next token)
    - objective: **Use a pretrained encoder** for a thesis task (fine-tune a head, or take its embeddings), and name what a transformer costs ($n^2$, data)
- Contents
### A · The Block
- Where S6 left us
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

## S8 · LLMs: The Model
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
- What S9 does about it
- The End

## S9 · LLMs: In Use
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
