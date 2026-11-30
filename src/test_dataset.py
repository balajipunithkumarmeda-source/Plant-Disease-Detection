
import sys
import datasets
import dill
from datasets import load_dataset_builder

print("Python:", sys.version)
print("Datasets:", datasets.__version__)
print("Dill:", dill.__version__)

print("\nLoading builder with explicit default configuration...")

builder = load_dataset_builder(
    path="mohanty/PlantVillage",
    name="default",
    trust_remote_code=True
)

print("\nBuilder loaded successfully!")
print("Builder:", type(builder).__name__)
print("Configuration:", builder.config.name)
print("Features:", builder.info.features)
