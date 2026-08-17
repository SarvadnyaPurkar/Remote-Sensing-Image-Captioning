# Remote Sensing Image Captioning
## Overview
This project benchmarks CNN encoders (ResNet50, MobileNetV2) with sequence decoders (LSTM, Transformer) to generate captions for remote‑sensing imagery.
The system was evaluated on the RSICD dataset (10.9K+ images), focusing on caption quality, efficiency, and robustness across different encoder‑decoder configurations.

## Results
Baseline Performance:  
Achieved 0.258 BLEU‑4 and 0.536 METEOR across 10.9K+ RSICD images.

Architecture Benchmarking:  
Compared 4 encoder‑decoder configurations (ResNet50/MobileNetV2 × LSTM/Transformer).

Efficiency Gains:  
Accelerated decoder experimentation by caching 1280‑D / 2048‑D CNN embeddings, conditioning LSTM states and Transformer memory tokens on visual features for autoregressive caption generation.

Error Analysis:  
Exposed a 49% BLEU‑4 degradation on long captions (drop from 0.2963 → 0.1495) via caption‑length and semantic slice analysis.
Complemented with Grad‑CAM visualization to diagnose failures in visual grounding.

## Features
Multi‑architecture benchmarking across CNN encoders and sequence decoders.

Embedding caching for faster experimentation.

Slice‑based evaluation to detect caption length and semantic weaknesses.

Grad‑CAM diagnostics for explainability and error tracing.

## Tech Stack
Frameworks: PyTorch, HuggingFace Transformers

Models: ResNet50, MobileNetV2, LSTM, Transformer

Dataset: RSICD (Remote Sensing Image Captioning Dataset)

Evaluation Metrics: BLEU‑4, METEOR
