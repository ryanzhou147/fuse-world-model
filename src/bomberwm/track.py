"""Weights & Biases runs: one W&B run per output folder, so a resume continues the same run.

WANDB_MODE=disabled turns it off (the tests do this).
"""

from pathlib import Path

import wandb

PROJECT = "fuse-world-model"


def start(out: Path, config: dict, job: str, resume: str = "allow"):
    """resume="never" fails if the id exists: a fresh run in a reused folder must not attach to
    the old W&B run, which would drop every step below the old last step."""
    return wandb.init(
        project=PROJECT,
        id=out.name,
        name=out.name,
        job_type=job,
        config={k: str(v) for k, v in config.items()},
        resume=resume,
        dir=out,
        # No host name, home paths, GPU id, account email or pip freeze in the upload.
        settings=wandb.Settings(x_disable_meta=True, x_save_requirements=False),
    )
