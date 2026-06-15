# MoE Router

This repository contains a small PyTorch Mixture-of-Experts (MoE) router that
learns to dispatch integer tokens `0` through `9` to one of two expert classes:

- expert `0`: even-number tokens
- expert `1`: odd-number tokens

The dispatch decision is produced by a learned embedding layer and linear gate.
There is no hardcoded parity rule in the router's `forward` or `dispatch`
methods; the mapping is learned from supervised training examples.

## Run

Install PyTorch, then train the router:

```bash
pip install torch
python moe_router.py
```

Expected output shows the final accuracy and the learned token-to-expert dispatch
table.
