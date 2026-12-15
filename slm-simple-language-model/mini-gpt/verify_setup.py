import sys
import platform
import torch
import numpy as np
import pandas as pd
import matplotlib
import datasets
import tokenizers


print("=" * 50)
print("MINIGPT ENVIRONMENT VERIFICATION")
print("=" * 50)


print("Python:", sys.version)
print("Platform:", platform.platform())
print("Architecture:", platform.machine())
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)


print("\nDevice availability:")


print("CUDA:", torch.cuda.is_available())
print("MPS:", torch.backends.mps.is_available())


if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"


print("\nSelected device:", device)


# Test tensor operations
x = torch.randn(3, 3).to(device)
y = torch.randn(3, 3).to(device)


z = x @ y


print("\nTensor multiplication:")
print(x)
print(y)
print(z)


print("\nTensor device:", z.device)


print("\nAll imports and tensor operations successful!")