# Reward over-optimisation

Redraws the RL half of the reward model size figure in *Scaling Laws for Reward Model
Overoptimization* (Gao et al., 2023) in the style of the slides.

```bash
python3 code/reward-overoptimisation/plot.py   # writes beamer/images/reward-overoptimisation.tex
```

`gao_rl_curves.json` was digitised from the image in the paper's source (`a_rl_rmsweep.png`), so
its values are approximate. They are least certain where curves overlap (KL below about 2), and the dashed
proxy curves are smoothed. The paper's fitted curves ("Gold (Fit)") are left out.
