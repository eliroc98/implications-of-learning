"""How much do the weights of Pythia-1B change between any two checkpoints?

For every parameter tensor (Q, K and V split by attention head) weight_changes.json stores
    norm_sq:    || W_a ||_F ^2          for every checkpoint a
    change_sq:  || W_b - W_a ||_F ^2    for every pair of checkpoints "a>b"
Squared norms add up, so plot.py can regroup them by component, layer or head and pick any
pair and any denominator, without the checkpoints.

All models are compared in bfloat16: the SFT and PPO weights are bfloat16 values, so the
float16 pre-training checkpoints are rounded to match.

Once the results are saved, the checkpoints are deleted from the Hugging Face cache
(--keep leaves them there).
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import torch
from safetensors import safe_open

from download import CHECKPOINTS, delete, path

RESULTS = Path(__file__).with_name("weight_changes.json")
N_HEADS, HIDDEN = 8, 2048
COMPONENTS = {  # module name -> component; attention.query_key_value is split into Q, K, V
    "attention.dense": "attn out", "mlp.dense_h_to_4h": "MLP in", "mlp.dense_4h_to_h": "MLP out",
    "input_layernorm": "LayerNorm", "post_attention_layernorm": "LayerNorm",
    "embed_in": "embedding", "embed_out": "unembedding", "final_layer_norm": "final LayerNorm",
}


def load(name):
    p = path(name)
    if p.endswith(".safetensors"):
        f = safe_open(p, "pt")
        return {k: f.get_tensor(k) for k in f.keys()}
    return torch.load(p, map_location="cpu", weights_only=True, mmap=True)


def is_weight(key):
    """Skip buffers: causal masks (attention.bias, masked_bias) and rotary frequencies."""
    return not key.endswith(("attention.bias", "masked_bias", "inv_freq"))


def same_precision(t):
    """Round to bfloat16, the precision shared by all models, then go to float32 for the maths."""
    return t.bfloat16().float()


def parts(key):
    """(description, function selecting it from the tensor) for each part of one parameter."""
    module, param = key.removeprefix("gpt_neox.").rsplit(".", 1)
    layer = None
    if module.startswith("layers."):
        _, layer, module = module.split(".", 2)
        layer = int(layer)
    info = {"layer": layer, "module": module, "param": param}
    if module != "attention.query_key_value":
        return [({**info, "component": COMPONENTS[module], "head": None}, lambda t: t)]
    # stored interleaved: (heads, 3, head_dim, ...)
    return [({**info, "component": c, "head": h},
             lambda t, h=h, i=i: t.reshape(N_HEADS, 3, HIDDEN // N_HEADS, -1)[h, i])
            for i, c in enumerate("QKV") for h in range(N_HEADS)]


def sq(t):
    return (t.double() ** 2).sum().item()


def compute(names):
    sds = {n: load(n) for n in names}
    keys = [k for k in sds[names[0]] if is_weight(k)]
    for n in names:
        assert {k for k in sds[n] if is_weight(k)} == set(keys), f"{n} has different parameters"
    records = []
    for key in keys:
        ts = {n: same_precision(sds[n][key]) for n in names}
        assert len({t.shape for t in ts.values()}) == 1, key
        for info, select in parts(key):
            ps = {n: select(t) for n, t in ts.items()}
            records.append({**info, "size": ps[names[0]].numel(),
                            "norm_sq": {n: sq(p) for n, p in ps.items()},
                            "change_sq": {f"{a}>{b}": sq(ps[b] - ps[a]) for a, b in combinations(names, 2)}})
    return {"checkpoints": list(names), "tensors": records}


def percent(data, before, after, relative_to=None, **where):
    """Change from one checkpoint to a later one, in % of the norm of `relative_to` (default: before).

    `where` selects tensors, e.g. component="Q", layer=3, head=0, param="weight".
    """
    rows = [r for r in data["tensors"] if all(r[k] == v for k, v in where.items())]
    return 100 * (sum(r["change_sq"][f"{before}>{after}"] for r in rows)
                  / sum(r["norm_sq"][relative_to or before] for r in rows)) ** 0.5


def save(data, file=RESULTS):
    rows = ",\n".join(json.dumps(r) for r in data["tensors"])
    file.write_text(f'{{"checkpoints": {json.dumps(data["checkpoints"])},\n"tensors": [\n{rows}\n]}}\n')
    assert json.loads(file.read_text()) == data  # readable and complete


def main():
    names = list(CHECKPOINTS)
    data = compute(names)
    save(data)
    components = list(dict.fromkeys(r["component"] for r in data["tensors"]))
    for a, b in zip(names, names[1:]):
        print(f"{a} -> {b}: all {percent(data, a, b):.3g}%  "
              + "  ".join(f"{c} {percent(data, a, b, component=c):.3g}%" for c in components))
    if "--keep" not in sys.argv:
        for n in names:
            delete(n)


if __name__ == "__main__":
    main()
