"""How much does each component of Pythia-1B change at each post-training stage?

For every component c and layer l we report the relative change

    || W_after - W_before ||_F / || W_base ||_F        (in %)

for SFT - base, PPO - SFT and PPO - base. The denominator is always the base model,
so the three heatmaps share one unit. Writes weight_changes.json.
"""
import json

import torch
from safetensors import safe_open

from download import path

STAGES = {"sft-base": ("base", "sft"), "ppo-sft": ("sft", "ppo"), "ppo-base": ("base", "ppo")}
COMPONENTS = ["Q", "K", "V", "attn out", "MLP in", "MLP out", "LayerNorm"]
N_LAYERS, N_HEADS, HIDDEN = 16, 8, 2048


def load(name):
    p = path(name)
    if p.endswith(".safetensors"):
        f = safe_open(p, "pt")
        return {k: f.get_tensor(k) for k in f.keys()}
    return torch.load(p, map_location="cpu", weights_only=True, mmap=True)


def tensors(sd, layer, component):
    """Tensors (weights and biases) of one component of one layer."""
    pre = f"gpt_neox.layers.{layer}."
    if component in "QKV":  # stored interleaved: (heads, 3, head_dim, ...)
        i = "QKV".index(component)
        return [sd[pre + f"attention.query_key_value.{s}"].float()
                .reshape(N_HEADS, 3, HIDDEN // N_HEADS, -1)[:, i] for s in ("weight", "bias")]
    names = {"attn out": ["attention.dense"], "MLP in": ["mlp.dense_h_to_4h"],
             "MLP out": ["mlp.dense_4h_to_h"],
             "LayerNorm": ["input_layernorm", "post_attention_layernorm"]}[component]
    return [sd[pre + f"{n}.{s}"].float() for n in names for s in ("weight", "bias")]


def is_weight(key):
    """Skip buffers: causal masks (attention.bias, masked_bias) and rotary frequencies."""
    return not key.endswith(("attention.bias", "masked_bias", "inv_freq"))


def sq(t):
    return (t.double() ** 2).sum().item()


def change(before, after, base, gets):
    """Relative change in %, accumulated one tensor group at a time to keep memory low."""
    num = den = 0.0
    for get in gets:
        for b, a, w in zip(get(before), get(after), get(base)):
            num += sq(a - b)
            den += sq(w)
    return 100 * (num / den) ** 0.5


def main():
    sds = {n: load(n) for n in ("base", "sft", "sft32", "ppo")}

    # 1. Is the float32 SFT upload the same run as the float16 one (seed 77713)?
    key = "gpt_neox.layers.0.mlp.dense_h_to_4h.weight"
    same = all(torch.equal(sds["sft32"][k].half(), v.half())
               for k, v in sds["sft"].items() if is_weight(k))
    print("float32 SFT upload is seed 77713:", same)
    # 2. Is PPO closer to this SFT run than to the base model?
    for n in ("base", "sft", "sft32"):
        print(f"  |ppo - {n}| on {key}:",
              round((sds["ppo"][key].float() - sds[n][key].float()).norm().item(), 4))
    # 3. float16 rounding floor, in % of the weight norm
    w = sds["ppo"][key].float()
    print("  float16 rounding floor (%):", round(100 * ((w.half().float() - w).norm() / w.norm()).item(), 4))
    if same:
        sds["sft"] = sds["sft32"]

    out = {"components": COMPONENTS, "stages": {}}
    for stage, (b, a) in STAGES.items():
        grid = [[change(sds[b], sds[a], sds["base"], [lambda sd: tensors(sd, l, c)])
                 for l in range(N_LAYERS)] for c in COMPONENTS]
        extra = {n: change(sds[b], sds[a], sds["base"], [lambda sd: [sd[k].float()]])
                 for n, k in (("embedding", "gpt_neox.embed_in.weight"), ("unembedding", "embed_out.weight"))}
        params = [k for k in sds["base"] if is_weight(k)]
        total = change(sds[b], sds[a], sds["base"], [lambda sd, k=k: [sd[k].float()] for k in params])
        out["stages"][stage] = {"grid": grid, **extra, "total": total}
        print(f"\n{stage}: total {total:.2f}%  " + "  ".join(f"{k} {v:.2f}%" for k, v in extra.items()))
        for c, row in zip(COMPONENTS, grid):
            print(f"{c:>10}", " ".join(f"{v:5.2f}" for v in row))
    with open("weight_changes.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
