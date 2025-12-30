"""
Results Cleanup Script

This script deletes all generated output files from the 'data/results' directory.
Use this to clean up previous run results before starting a new test.

Usage:
    python clean_results.py
"""

import os
import shutil

def clean_results():
    # Define the path to the results directory
    # Using os.path.join ensures cross-platform compatibility
    results_dir = os.path.join(os.path.dirname(__file__), "data", "results")

    print(f"Cleaning directory: {results_dir}")

    # Check if directory exists
    if not os.path.exists(results_dir):
        print(f"Directory not found: {results_dir}")
        # Optionally recreate it if it's missing, though not strictly necessary here
        # os.makedirs(results_dir)
        return

    # Iterate over all items in the directory
    for filename in os.listdir(results_dir):
        # Full path to the item
        file_path = os.path.join(results_dir, filename)
        
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                # Remove file or symbolic link
                os.unlink(file_path)
                print(f"Deleted file: {filename}")
            elif os.path.isdir(file_path):
                # Remove directory and all its contents
                shutil.rmtree(file_path)
                print(f"Deleted folder: {filename}")
        except Exception as e:
            print(f"Failed to delete {file_path}. Reason: {e}")

    print("\n✓ Cleanup complete!")

if __name__ == "__main__":
    # Ask for confirmation to prevent accidental deletion
    response = input("Are you sure you want to delete all files in 'data/results'? (y/n): ")
    if response.lower() == 'y':
        clean_results()
    else:
        print("Cleanup cancelled.")

