# run_pipeline.py
# Runs the entire ML pipeline in one command.
# Usage: python run_pipeline.py

import subprocess
import sys
import time

steps = [
    ("Preprocessing",       "src/preprocess.py"),
    ("Feature Engineering", "src/features.py"),
    ("Training",            "src/train.py"),
    ("Evaluation",          "src/evaluate.py"),
    ("Explainability",      "src/explain.py"),
]

def run_step(name, path):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    start   = time.time()
    result  = subprocess.run([sys.executable, path], capture_output=False)
    elapsed = round(time.time() - start, 1)
    if result.returncode != 0:
        print(f"\n❌ Failed at: {name}")
        sys.exit(1)
    print(f"✅ {name} complete. ({elapsed}s)")

if __name__ == "__main__":
    print("\n🚀 Starting Fraud Detection Pipeline...\n")
    total_start = time.time()
    for name, path in steps:
        run_step(name, path)
    total = round(time.time() - total_start, 1)
    print(f"\n🎉 Full pipeline complete in {total}s.")
    print("   Launch the app: streamlit run app/streamlit_app.py\n")