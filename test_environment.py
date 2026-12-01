
import torch
import numpy as np
import pandas as pd
import PIL
import sklearn
import transformers

print("PROJECT ENVIRONMENT CHECK")
print("-" * 35)

print("Python:", __import__("sys").version)
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Pillow:", PIL.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Transformers:", transformers.__version__)

print("-" * 35)
print("Environment ready!")
