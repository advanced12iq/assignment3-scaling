from __future__ import annotations
import os
import json

# import time

os.environ.setdefault("A3_API_KEY", "06123456")

from cs336_scaling.client import get_budget, list_experiments, submit_experiment
from cs336_scaling.training.training_config import TrainingConfig


def print_budget():
    b = get_budget()
    print(b)
    # print(b.remaining_gpu_seconds)


def dump_experiments(out="experiments_dump.json"):
    exps = list_experiments()
    data = [e.model_dump(mode="json") for e in exps]
    with open(out, "w") as f:
        json.dump(data, f, indent=2)
    print(f"wrote {len(data)} experiments to {out}")


SMALL_CONFIG = {
    "architecture_config": {
        "hidden_size": 512,
        "intermediate_size": 1344,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "num_hidden_layers": 6,
        "vocab_size": 32000,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
    },
    "optimizer_config": {
        "kind": "adamw",
        "lr_scheduler": {
            "init_value": 0.0,
            "peak_value": 3e-4,
            "warmup_frac": 0.05,
            "final_lr_frac": 0.1,
        },
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "eps_root": 0.0,
        "grad_clip_norm": 1.0,
    },
    "train_batch_size": 128,
    "val_batch_size": 32,
    "total_train_tokens": 500_000_000,
    "max_runtime_seconds": 3600,
}


def try_submit():
    cfg = TrainingConfig.model_validate(SMALL_CONFIG)
    print(cfg.total_optimizer_steps)
    # resp = submit_experiment(cfg)
    # print(resp)


if __name__ == "__main__":
    print_budget()
    # dump_experiments()
    # try_submit()
    print("end")
