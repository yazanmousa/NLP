# NLP Assignments

Course assignments by **Yazan Mousa** and **Mykola Chuprynskyy**.

## Assignment 2A — GloVe: Vectorial Word Representations

**[glove_word_vectors.ipynb](glove_word_vectors.ipynb)**

Implements a small-scale variant of the [GloVe paper](https://nlp.stanford.edu/pubs/glove.pdf) trained on the Harry Potter book corpus.

Topics covered:
- Co-occurrence matrix construction and probability estimation
- GloVe weighting function and loss
- Training word embeddings with PyTorch (`nn.Embedding`, Adam)
- Cosine similarity and word analogy tasks (`w_b - w_a + w_c`)
- Reconstructing co-occurrence counts from raw text (tokenization, stopword removal, chapter-scoped windows)

## Assignment 2B — Sequence Processing with Recurrent Neural Networks

**[recurrent_neural_networks.ipynb](recurrent_neural_networks.ipynb)**

Builds and trains recurrent neural network models for sequence-level NLP tasks.

Topics covered:
- Simple RNNs (SRNs) and gated architectures
- Sequence classification and language modeling
- Training and evaluating RNN models with PyTorch

## Setup

Notebooks are designed to run in [Google Colab](https://colab.research.google.com/). Required packages: `torch`, `numpy`, `pandas`, `spacy`, `nltk`, `matplotlib`.
