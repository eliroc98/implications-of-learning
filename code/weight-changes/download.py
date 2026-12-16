"""The Pythia-1B checkpoints along training: pre-training steps, SFT, PPO.

Pre-training steps are branches of EleutherAI/pythia-1b-deduped. Only model.safetensors
holds the weights of that step: pytorch_model.bin is the final model on every branch.

SFT and PPO come from "The N+ Implementation Details of RLHF with PPO" (Huang et al., 2024).
The SFT upload is seed 77713, the run the PPO config names as its starting point (checked
against vwxyzjn's float16 upload of sft__77713__1708611267: identical weights).
"""
from pathlib import Path

from huggingface_hub import hf_hub_download, scan_cache_dir

PYTHIA = "EleutherAI/pythia-1b-deduped"
CLEANRL = "cleanrl/EleutherAI_pythia-1b-deduped__{}__tldr"
CHECKPOINTS = {  # in training order
    "step0": (PYTHIA, "step0", "model.safetensors"),
    "step1000": (PYTHIA, "step1000", "model.safetensors"),
    "step10000": (PYTHIA, "step10000", "model.safetensors"),
    "step50000": (PYTHIA, "step50000", "model.safetensors"),
    "step143000": (PYTHIA, "main", "model.safetensors"),  # the base model
    "sft": (CLEANRL.format("sft"), "main", "pytorch_model.bin"),
    "ppo": (CLEANRL.format("ppo"), "main", "pytorch_model.bin"),
}


def path(name):
    repo, revision, filename = CHECKPOINTS[name]
    return hf_hub_download(repo, filename, revision=revision)


def delete(name):
    """Remove one checkpoint from the Hugging Face cache, and nothing else."""
    commit = Path(path(name)).parent.name  # .../snapshots/<commit>/<filename>
    strategy = scan_cache_dir().delete_revisions(commit)
    print(f"deleting {name} ({strategy.expected_freed_size_str})")
    strategy.execute()


if __name__ == "__main__":
    for name in CHECKPOINTS:
        print(name, path(name))
