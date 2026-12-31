"""LoRA from scratch: teach BERT a new task by training less than 1% of its numbers"""
import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # plain PyTorch is enough. Do not let transformers fetch compiled extras
