# Weight changes along training

How much Pythia-1B's weights change from one checkpoint to the next: pre-training (steps 0,
1k, 10k, 50k, 143k), then SFT, then RL (PPO), as a % of the norm of the previous checkpoint.

The SFT and PPO checkpoints come from *The N+ Implementation Details of RLHF with PPO*
(Huang et al., 2024, arXiv:2403.17031), trained on Reddit TL;DR summarisation.

## Change the plots

`weight_changes.json` has everything the plots need, so no models have to be downloaded:

```bash
cd code/weight-changes
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python plot.py
```

This writes two figures to `beamer/images`; use either with `\input{images/...}`:

- `weight-changes.tex`: one line per layer, the median over its 7 components (Q, K, V, attn out,
  MLP in, MLP out, LayerNorm), shaded from the 25th to the 75th percentile.
- `weight-changes-panels.tex`: one panel per component, one line per layer.

`weight_changes.json` stores, for every parameter tensor (Q, K and V split by head), its squared
norm at every checkpoint and the squared norm of the change between every pair of checkpoints.
`percent()` in `compute.py` turns any selection of these into a % change.

## Recompute the differences

Only needed to add checkpoints. Downloads about 16 GB, all of which must fit on disk at once. No GPU.

```bash
python download.py   # optional: compute.py also downloads what is missing
python compute.py    # writes weight_changes.json, then deletes the checkpoints (--keep to keep them)
```

All models are compared in bfloat16, the precision of the SFT and PPO weights. The pre-training
checkpoints are float16 and get rounded; otherwise that rounding would count as an SFT change.
