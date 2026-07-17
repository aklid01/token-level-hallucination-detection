import os
import json
import matplotlib.pyplot as plt

def ensure_dirs():
    os.makedirs("results/figures", exist_ok=True)

def save_plot(filename: str):
    ensure_dirs()
    path = os.path.join("results", "figures", filename)
    plt.savefig(path, dpi=150)
    print(f"\n  [OUTPUT] Line plot saved as '{path}'")

def save_json(filename: str, data: dict):
    ensure_dirs()
    path = os.path.join("results", filename)
    with open(path, "w") as f:
        json.dump(data, f, indent=4)
    print(f"  [OUTPUT] Metrics saved to '{path}'")
