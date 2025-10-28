#!/usr/bin/env python3
import sys, torch, transformers, os
print("Python:", sys.executable)
print("Torch version:", torch.__version__)
print("Torch.build CUDA tag:", torch.version.cuda)   # e.g., '12.1' or None
print("CUDA available:", torch.cuda.is_available())
print("Device count:", torch.cuda.device_count())
print("Transformers:", transformers.__version__)
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
