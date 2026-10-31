import os

# Tests run on the CPU. Adam still touches CUDA when it is visible, and fails if the GPU is full.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["WANDB_MODE"] = "disabled"  # tests never upload

import torch  # noqa: E402

# Test batches are tiny: more threads only contend, and took a test from 5 s to 4 min under load.
torch.set_num_threads(1)
