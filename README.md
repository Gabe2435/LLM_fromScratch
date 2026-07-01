# LLMs from Scratch: Exercises & Custom Implementations

## Overview
This repository contains my exercises, notes, and custom code implementations developed while studying [*Build a Large Language Model (From Scratch)*] by Sebastian Raschka. 

While the repository serves as a tracker for the book's guided exercises, I also use it as a sandbox to experiment with alternative architectures, writing my own implementations of modern LLM mechanisms.

## Repository Contents

### `Attention.ipynb`
A deep dive into various attention mechanisms, comparing standard implementations with more efficient modern approaches.
* **Book Exercises:**
  * Standard Multi-Head Attention (MHA).
  * MHA utilizing PyTorch's built-in Flash Attention (`scaled_dot_product_attention`).
* **Personal Implementations:**
  * **Grouped Query Attention (GQA):** Custom implementations to simulate Key-Value (KV) cache memory savings, explored through both `repeat_interleave` and broadcasting techniques.
  * **Sparse Attention:** (Work in Progress).

### `Dataset.ipynb`
Focuses on the data ingestion and preparation pipeline required to train a language model.
* Implementation of a custom PyTorch `Dataset` and `DataLoader`.
* Text tokenization utilizing OpenAI's `tiktoken` (GPT-2 encoding).
* Chunking text using sliding windows (managing context length and stride).
* Combination of Token Embeddings and Positional Embeddings.

## Tech Stack
* **Python**
* **PyTorch**
* **Tiktoken**

## Getting Started
To run the notebooks locally, ensure you have the required dependencies installed:

```bash
pip install torch tiktoken