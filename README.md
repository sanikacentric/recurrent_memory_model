# Recurrent Memory Model (RMM)

A Python/Jupyter implementation of a **Recurrent Memory Model** — an architecture that combines recurrent neural network-style memory with modern sequence modeling to give AI models persistent, updatable memory across multiple interactions.

## Overview

Traditional language models process each input independently without remembering previous context. The Recurrent Memory Model (RMM) addresses this by maintaining a **memory state** that gets updated at each step — similar to how LSTMs maintain hidden state, but designed specifically for large language model contexts.

## Key Concepts

### How It Works

1. **Memory State (M)** — A persistent matrix of embeddings that stores compressed knowledge
2. **Read Operation** — The model queries memory using attention to retrieve relevant context
3. **Write Operation** — After each interaction, new information is written back into memory
4. **Memory Update Rule** — Combines old memory with new information using a gating mechanism:

```
M_new = gate * M_old + (1 - gate) * new_info
```

### Components
- **Memory Encoder** — Encodes current input into memory-compatible format
- **Memory Reader** — Attention-based retrieval from stored memories
- **Memory Writer** — Updates memory state with new information
- **Output Decoder** — Generates responses conditioned on retrieved memory

## Architecture

```
Input → Encoder → [Read from Memory] → Process → Generate Output
                        ↑                              ↓
                   Memory State ←─── [Write to Memory] ←┘
```

## Files

| File | Description |
|------|-------------|
| `recurrent_memory_model.ipynb` | Main notebook with full RMM implementation |
| `RMM_memory_model.docx` | Architecture documentation and design notes |

## Use Cases

- **Multi-turn chatbots** — Remember context across long conversations
- **Personalized AI assistants** — Retain user preferences over sessions
- **Document Q&A** — Store and retrieve facts from large document sets
- **Continual learning** — Update knowledge without catastrophic forgetting

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3 | Core language |
| Jupyter Notebook | Interactive development |
| PyTorch / NumPy | Tensor operations and neural network layers |
| Transformers | Pre-trained model integration |

## Getting Started

```bash
git clone https://github.com/sanikacentric/recurrent_memory_model.git
cd recurrent_memory_model
pip install torch transformers numpy jupyter
jupyter notebook
```

Open `recurrent_memory_model.ipynb` and run all cells.

## Related Work

- **MemGPT** — OS-inspired memory management for LLMs
- **LSTM** — Classic recurrent memory for sequences
- **Transformer-XL** — Extends transformer memory with recurrence
- **RAG (Retrieval Augmented Generation)** — External memory via vector stores

## License

Open source — for educational and research purposes.
