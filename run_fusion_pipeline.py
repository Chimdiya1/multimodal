"""
Master Pipeline Script for Multimodal Fusion Experiments.

Runs the complete fusion pipeline:
1. Feature extraction
2. Model training
3. Test evaluation
"""

import subprocess
import sys
import time
from datetime import datetime
import os

print("="*80)
print(" "*15 + "MULTIMODAL FUSION PIPELINE")
print("="*80)
print(f"\nStarted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# Use venv Python interpreter - try multiple paths
venv_paths = [
    "../../venv/bin/python3",
    "../venv/bin/python3",
    "/Users/chimdiaanyiam/Desktop/school/dissertation/venv/bin/python3"
]

venv_python = None
for path in venv_paths:
    if os.path.exists(path):
        venv_python = path
        print(f"Found venv Python at: {venv_python}")
        break

if venv_python is None:
    print("ERROR: Could not find venv Python interpreter")
    print("Please ensure the virtual environment is set up at:")
    print("  /Users/chimdiaanyiam/Desktop/school/dissertation/venv/")
    sys.exit(1)

# Define pipeline
pipeline = [
    ("extract_features.py", "Feature Extraction"),
    ("train_early_fusion.py", "Model Training"),
]

start_time = time.time()
results = []

for i, (script_name, description) in enumerate(pipeline, 1):
    print(f"\n[{i}/{len(pipeline)}] {description}")
    print("-" * 80)
    print(f"Executing: {script_name}\n")

    script_start = time.time()

    try:
        result = subprocess.run(
            [venv_python, script_name],
            check=True,
            capture_output=False,
            text=True
        )

        script_duration = time.time() - script_start
        print(f"\n✓ Completed in {script_duration:.2f} seconds")

        results.append({
            'script': script_name,
            'description': description,
            'status': 'SUCCESS',
            'duration': script_duration
        })

    except subprocess.CalledProcessError as e:
        script_duration = time.time() - script_start
        print(f"\n✗ FAILED after {script_duration:.2f} seconds")
        print(f"Error: {e}")

        results.append({
            'script': script_name,
            'description': description,
            'status': 'FAILED',
            'duration': script_duration
        })

        print("\nPipeline stopped due to error.")
        sys.exit(1)

# Summary
total_duration = time.time() - start_time

print("\n" + "="*80)
print("PIPELINE EXECUTION SUMMARY")
print("="*80)

print(f"\n{'#':<4} {'Script':<35} {'Status':<12} {'Duration':<12}")
print("-" * 80)

for i, result in enumerate(results, 1):
    status_symbol = "✓" if result['status'] == 'SUCCESS' else "✗"
    print(f"{i:<4} {result['script']:<35} {status_symbol} {result['status']:<10} {result['duration']:>6.2f}s")

print("-" * 80)
print(f"{'TOTAL':<40} {'':<12} {total_duration:>6.2f}s")

successes = sum(1 for r in results if r['status'] == 'SUCCESS')
print(f"\nCompleted: {successes}/{len(pipeline)} steps")
print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Total runtime: {total_duration:.2f} seconds ({total_duration/60:.2f} minutes)")

print("\n" + "="*80)
print("MULTIMODAL FUSION PIPELINE COMPLETE")
print("="*80)

print("\nOutput directories:")
print("  features/ - Cached feature arrays")
print("  checkpoints/ - Trained model weights")
print("  results/ - Metrics, predictions, learning curves")

print("\nNext steps:")
print("  1. Run run_ablations.py for ablation experiments")
print("  2. Run evaluate_fusion.py for detailed evaluation")
print("  3. Run visualize_fusion_results.py for visualizations")
