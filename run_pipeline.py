"""
Single script to run the complete analysis pipeline.
Downloads streams, extracts features, performs analysis.
"""

import subprocess
import sys
from pathlib import Path

def run_step(script_name, description):
    """Run a pipeline step and handle errors."""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print('='*60)
    
    result = subprocess.run([sys.executable, f"src/{script_name}"], 
                          capture_output=False)
    
    if result.returncode != 0:
        print(f"\nERROR: {script_name} failed")
        sys.exit(1)
    
    return True

def main():
    print("\n" + "="*60)
    print("STREAM PERFORMANCE ANALYSIS PIPELINE")
    print("="*60)
    
    # Run pipeline steps
    steps = [
        ("download.py", "Download Streams"),
        ("extract.py", "Extract Features"),
        ("analyze.py", "Statistical Analysis")
    ]
    
    for script, description in steps:
        run_step(script, description)
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print("\nResults saved to results/ directory:")
    print("- features.csv (raw data with scores)")
    print("- comparison_boxplots.png (visualizations)")
    print("- analysis_summary.txt (statistics)")
    print()

if __name__ == "__main__":
    main()
