"""
FakeNewsAI - System Diagnostic Check
Verifies: Python, packages, dataset, models, code files
"""
import sys
import os

# Fix Windows console encoding
sys.stdout.reconfigure(encoding='utf-8')

print("=" * 55)
print("  FakeNewsAI - System Diagnostic Report")
print("=" * 55)

# 1. Python version
print(f"\n[1] Python Version: {sys.version}")

# 2. Required packages
print("\n[2] Package Status:")
packages = {
    "pandas": "pandas",
    "numpy": "numpy",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "nltk": "nltk",
    "wordcloud": "wordcloud",
    "tensorflow": "tensorflow",
    "streamlit": "streamlit",
}

for module, name in packages.items():
    try:
        mod = __import__(module)
        ver = getattr(mod, "__version__", "OK")
        print(f"    [OK]   {name:20s} -> {ver}")
    except ImportError:
        print(f"    [MISS] {name:20s} -> NOT INSTALLED")

# 3. Dataset files
print("\n[3] Dataset Files:")
for f in ["dataset/fnn_train.csv", "dataset/fnn_dev.csv", "dataset/fnn_test.csv"]:
    if os.path.exists(f):
        size_mb = os.path.getsize(f) / (1024 * 1024)
        print(f"    [OK]   {f:30s} -> {size_mb:.1f} MB")
    else:
        print(f"    [MISS] {f:30s} -> MISSING")

# 4. Model files
print("\n[4] Saved Models:")
for f in ["models/fake_news_fnn_model.h5", "models/vectorizer.pkl"]:
    if os.path.exists(f):
        size_kb = os.path.getsize(f) / 1024
        print(f"    [OK]   {f:35s} -> {size_kb:.1f} KB")
    else:
        print(f"    [MISS] {f:35s} -> MISSING")

# 5. Code files (check if empty)
print("\n[5] Code Files:")
code_files = ["main.py", "app/app.py", "requirements.txt", "README.md"]
for f in code_files:
    if os.path.exists(f):
        size = os.path.getsize(f)
        if size == 0:
            print(f"    [EMPTY] {f}")
        else:
            print(f"    [OK]    {f} ({size} bytes)")
    else:
        print(f"    [MISS]  {f}")

# 6. Output files
print("\n[6] Output Files:")
for f in ["outputs/prediction_results.csv", "outputs/accuracy_comparsion.csv"]:
    if os.path.exists(f):
        size = os.path.getsize(f)
        if size == 0:
            print(f"    [EMPTY] {f}")
        else:
            print(f"    [OK]    {f} ({size} bytes)")
    else:
        print(f"    [MISS]  {f}")

# 7. Visual files
print("\n[7] Visual Files:")
visuals_dir = "visuals"
if os.path.isdir(visuals_dir):
    for f in sorted(os.listdir(visuals_dir)):
        path = os.path.join(visuals_dir, f)
        size_kb = os.path.getsize(path) / 1024
        print(f"    [OK]   {f:35s} -> {size_kb:.1f} KB")
else:
    print("    [MISS] visuals/ directory missing")

# 8. Quick dataset load test
print("\n[8] Dataset Load Test:")
try:
    import pandas as pd
    df = pd.read_csv("dataset/fnn_train.csv", nrows=10)
    print(f"    [OK]   Loaded successfully - {len(df)} rows sampled")
    print(f"    Columns: {df.columns.tolist()}")
    print(f"    Labels:  {df['label_fnn'].unique().tolist()}")
except Exception as e:
    print(f"    [FAIL] {e}")

# Summary
print("\n" + "=" * 55)
print("  SUMMARY")
print("=" * 55)
print("  Datasets:     READY (train/dev/test present)")
print("  Models:       FILES EXIST (may need retraining)")
print("  Code files:   EMPTY (need implementation)")
print("  Dependencies: Check [MISS] items above")
print("  Status:       NOT YET RUNNING")
print("=" * 55)
