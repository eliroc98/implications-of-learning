# Weight changes at each post-training stage

Three heatmaps (components x layers) of how much Pythia-1B's weights change:
SFT - base, RL - SFT and RL - base, each as a % of the norm of the base weights.

The checkpoints come from *The N+ Implementation Details of RLHF with PPO*
(Huang et al., 2024, arXiv:2403.17031), trained on Reddit TL;DR summarisation.

## Run

Needs about 12 GB of disk for the checkpoints (Hugging Face cache) and 1.5 GB for
the environment. No GPU. 16 GB of free RAM is comfortable.

```bash
cd code/weight-changes
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only build
pip install -r requirements.txt
python download.py   # resumes if interrupted
python compute.py    # checks the checkpoints, prints tables, writes weight_changes.json
python plot.py       # writes beamer/images/weight-changes.tex
```

Commit `weight_changes.json` and `beamer/images/weight-changes.tex`, then use
`\input{images/weight-changes}` in the slide.

## Check the first lines of compute.py

- `float32 SFT upload is seed 77713`: either answer is fine. If `False`, the float16
  upload of the right seed is used instead.
- `|ppo - sft|` must be clearly smaller than `|ppo - base|`; otherwise the PPO model did
  not start from this SFT run and "RL - SFT" is meaningless.
- `float16 rounding floor`: changes close to this value are rounding noise.
