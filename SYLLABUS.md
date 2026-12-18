# GRAD-E1394: Deep Learning - syllabus

## 1. General information

| | |
| --- | --- |
| Instructor | Henry Baker, Hertie School Data Science Lab |
| Programme | Master of Data Science |
| Language of instruction | English |
| Format | ten sessions, each with slides, a written handout and a self-study lab |

## 2. Course contents and learning objectives

### Course contents

An introduction to deep learning. The first sessions build the foundations: what makes deep learning different, what a network computes, and how it is trained (the training loop and backpropagation). The course then follows the data types: convolutions for images, then recurrence, attention and the transformer for sequences and text. It ends with large language models: how one is made, how it writes and where it fails, and how to use one as a method.

### Main learning objectives

By the end of the course students can:

- situate any deep-learning method or paper on a map of the field, and say what they would need to learn to use it;
- explain the training loop (model, loss, optimiser, backpropagation, generalisation) and diagnose a training run from its curves;
- explain the inductive biases behind convolutional, recurrent and attention-based models, and choose between them for a given data type;
- explain how a large language model is made, how it generates text and where it fails;
- use pretrained models and LLMs (prompting, fine-tuning, parameter-efficient methods, retrieval) and evaluate them honestly;
- decide when *not* to use deep learning.

### Target group and prerequisites

Master of Data Science students who have completed an introductory machine learning course. Working Python is assumed; lab 01 and the *Python foundations* extra cover what the course relies on.

## 3. Structure

One deck per session under `lectures/` (`lectures/NN_slug/slides.qmd`, each rendering to slides and a handout), ten self-study labs under `labs/`, handouts on further topics under `extras/`, and further reading in `readings/READINGS.md`. All exercises are formative: every lab exercise has a worked solution.

## 4. Sessions and readings

| | Session | Labs | Reading (sections of `readings/READINGS.md`) |
|---|---|---|---|
| S1 | Intro and what is deep learning? | lab 01 | [1](readings/READINGS.md#01), [2](readings/READINGS.md#02) |
| S2 | The engine I: inference | lab 02 | [1](readings/READINGS.md#02), [2](readings/READINGS.md#03) |
| S3 | The engine II: training | lab 02, lab 03 | [1](readings/READINGS.md#03), [2](readings/READINGS.md#04) |
| S4 | Spatial data and CNNs | lab 04, lab 05 | [1](readings/READINGS.md#05) |
| S4b | Residual connections (bonus) | lab 05 | [1](readings/READINGS.md#05) |
| S5 | Sequence data and language modelling | - | [1](readings/READINGS.md#06) |
| S6 | Recurrence: RNNs | lab 06, lab 07 | [1](readings/READINGS.md#06) |
| S7 | Transformers I: attention | lab 08 | [1](readings/READINGS.md#06), [2](readings/READINGS.md#07) |
| S8 | Transformers II: the architecture | lab 09 | [1](readings/READINGS.md#07) |
| S9 | LLMs I: the model (work in progress) | - | [1](readings/READINGS.md#08) |
| S10 | LLMs II: in use (work in progress) | lab 10 | [1](readings/READINGS.md#08) |
