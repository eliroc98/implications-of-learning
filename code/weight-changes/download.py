"""Download the Pythia-1B checkpoints (base, SFT, PPO) into the Hugging Face cache (about 12 GB).

All come from "The N+ Implementation Details of RLHF with PPO" (Huang et al., 2024).
The PPO config names `sft_model_77713` as its starting point, so the SFT run with
seed 77713 is the right one to compare it with.
"""
from huggingface_hub import hf_hub_download

ORG = "EleutherAI_pythia-1b-deduped"
CHECKPOINTS = {
    "base": ("EleutherAI/pythia-1b-deduped", "main", "model.safetensors"),
    # float16 upload of the SFT run the PPO model started from
    "sft": (f"vwxyzjn/{ORG}__sft__tldr", "sft__77713__1708611267", "pytorch_model.bin"),
    # float32 upload; which seed it is gets checked in compute.py
    "sft32": (f"cleanrl/{ORG}__sft__tldr", "main", "pytorch_model.bin"),
    "ppo": (f"cleanrl/{ORG}__ppo__tldr", "main", "pytorch_model.bin"),
}


def path(name):
    repo, revision, filename = CHECKPOINTS[name]
    return hf_hub_download(repo, filename, revision=revision)


if __name__ == "__main__":
    for name in CHECKPOINTS:
        print(name, path(name))
