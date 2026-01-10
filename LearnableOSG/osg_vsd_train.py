import os
import time
import shutil
import sys
import subprocess
from argparse import ArgumentParser
import matplotlib.pyplot as plt

import torch
import OSG_VSD as OSG
import numpy as np

np.set_printoptions(linewidth=300)
import osg_vsd_dataset
import OptimalSequentialGrouping


def run_validation_check(iteration):
    """
    Runs the validation script for a single video and shows key metrics.
    """
    print(f"\n{'='*60}")
    print(f"  VALIDATION - Epoch {iteration}")
    print(f"{'='*60}")
    
    cmd = [
        sys.executable, 
        "validate_single_video.py", 
        "--mode", "validation",
        "--epoch", str(iteration)
    ]
    
    try:
        env = os.environ.copy()
        # Run from parent directory
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=os.path.dirname(os.getcwd()) if os.path.basename(os.getcwd()) == "LearnableOSG" else os.getcwd())
        
        if result.returncode != 0:
            print(f"  [X] Validation failed!")
            if result.stderr:
                print(f"  Error: {result.stderr[-300:]}")
        else:
            # Try to read and display metrics
            import json
            metrics_file = os.path.join("validation_logs", f"epoch_{iteration}", "metrics.json")
            # Also check parent dir
            if not os.path.exists(metrics_file):
                parent_metrics = os.path.join("..", "validation_logs", f"epoch_{iteration}", "metrics.json")
                if os.path.exists(parent_metrics):
                    metrics_file = parent_metrics
            
            if os.path.exists(metrics_file):
                with open(metrics_file, 'r') as f:
                    m = json.load(f)
                print(f"  [OK] Validation complete!")
                print(f"  Results:")
                print(f"     - Estimated K: {m.get('estimated_k', 'N/A')}")
                print(f"     - F-Score: {m.get('f_score', 0):.4f}")
                print(f"     - Max Distance: {m.get('max_distance', 0):.4f}")
                print(f"     - Mean Distance: {m.get('mean_distance', 0):.4f}")
                
                # Health check
                max_dist = m.get('max_distance', 0)
                if max_dist < 0.1:
                    print(f"  [!] WARNING: Very small distances - possible normalization issue!")
                elif max_dist > 0.3:
                    print(f"  [OK] Distance values healthy")
            else:
                print(f"  [OK] Validation complete (metrics file not found)")
                # Extract from stdout
                for line in result.stdout.splitlines():
                    if "F-Score" in line or "Estimated K" in line or "Validation complete" in line:
                        print(f"     {line}")

    except Exception as e:
        print(f"  [X] Validation error: {e}")
    
    print(f"{'='*60}\n")


def CLossTest(
    args,
    data_folder_path="h5",
    modality="visual",
    num_iters=1001,
    stop_param=0.75, # Updated to 0.75 (Stop when loss drops by 25%)
    BN=True,
    DO=0.0,
    dist_metric="cosine",
    dist_type="EMBEDDING",
    learning_rate=0.0001, # Updated to 0.0001 (Slower, more stable)
    weight_decay=0,
):
    if modality == "visual":
        d, K_max = 2048, 5
        feature_sizes = [d, 3000, 3000, 1000, 100]
    elif modality == "audio":
        d, K_max = 128, 5
        feature_sizes = [d, 200, 200, 100, 20]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    vsd_dataset = osg_vsd_dataset.OSG_VSD_DATASET(path_to_h5=data_folder_path, device=device)
    
    total_len = len(vsd_dataset)
    if total_len == 0:
        raise ValueError(f"No dataset files found in {data_folder_path}")
        
    # Dynamically calculate split based on dataset size
    # Use ~10% for testing, ensure at least 1 test file
    test_len = max(1, int(total_len * 0.1))
    train_len = total_len - test_len
    print(f"Dataset found: {total_len} files. Split: {train_len} Train, {test_len} Test.")

    generator1 = torch.Generator().manual_seed(42)
    train_data, test_data = torch.utils.data.random_split(vsd_dataset, [train_len, test_len], generator=generator1)

    train_dataloader = torch.utils.data.DataLoader(
        train_data, collate_fn=osg_vsd_dataset.my_collate, batch_size=args.b_size
    )
    test_dataloader = torch.utils.data.DataLoader(
        test_data, collate_fn=osg_vsd_dataset.my_collate, batch_size=1
    )

    OSG_model = OSG.OSG_C(
        feature_sizes,
        K_max=K_max,
        BN=BN,
        DO=DO,
        dist_type=dist_type,
        dist_metric=dist_metric,
        device=device,
    )

    OSG_model.to(device)

    # --- Load checkpoint if exists (Resume Training) ---
    # Check both files and load the most recently modified one
    checkpoint_files = ["osg_model_checkpoint.pth", "osg_model_final.pth"]
    existing_files = [f for f in checkpoint_files if os.path.exists(f)]
    
    if existing_files:
        # Find the latest file based on modification time
        latest_file = max(existing_files, key=os.path.getmtime)
        print(f"Found checkpoints: {existing_files}")
        print(f"Loading LATEST model from {latest_file} (Last modified: {time.ctime(os.path.getmtime(latest_file))})...")
        
        try:
            OSG_model.load_state_dict(torch.load(latest_file, map_location=device))
            print("[OK] Resuming training from existing weights.")
        except Exception as e:
            print(f"Could not load checkpoint: {e}. Starting from scratch.")
    else:
        print("No checkpoint found. Starting training from scratch.")
    # ---------------------------------------------------

    optimizer = torch.optim.Adam(
        OSG_model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    print("Starting")
    print(
        "network",
        feature_sizes,
        "dist_type",
        dist_type,
        "dist_metric",
        dist_metric,
        "stop_param",
        stop_param,
        "modality",
        modality,
    )

    first_loss = 0
    
    # If resuming, we might want to capture the initial loss as baseline or just use current
    # But since 'first_loss' is used for stopping criteria, we need to handle it carefully.
    # For simplicity, we'll treat the first iteration of THIS run as the baseline for stopping THIS run.
    
    try:
        for iteration in range(num_iters):
            print(f"\n--- Iteration {iteration+1}/{num_iters} ---")
            optimizer.zero_grad()
            all_loss = 0

            # Training Loop
            for i, a_batch in enumerate(train_dataloader):
                x, t = a_batch

                # Forward pass
                T_pred_new = OSG_model(x.to(device))
                loss = OSG.my_Tloss(T_pred_new.to(device), t.to(device), device=device)
                
                # Print batch loss
                current_loss = loss.item()
                all_loss += current_loss
                print(f"  Batch {i+1}/{len(train_dataloader)} | Loss: {current_loss:.4f}", end='\r', flush=True)

                loss.backward()
            
            print(flush=True) # Newline after batch progress

            if iteration == 0:
                first_loss = all_loss
                print(f"  Baseline Loss for this run: {first_loss:.4f}")

            optimizer.step()

            # Evaluation Loop
            print("  Evaluating on Test Set...", flush=True)
            OSG_np = OptimalSequentialGrouping.OptimalSequentialGrouping()

            F_trn = 0
            for index in range(len(test_data)):
                # print(test_data[index])
                x_orig, t_orig = test_data[index]
                t = t_orig.cpu().numpy()
                D_temp = OSG_model.DIST_FUNC(x_orig.unsqueeze(0))
                D_new = D_temp.squeeze(0).cpu().detach().numpy()
                boundaries_new = OSG_np.blockDivideDSum(D_new, t.size)
                F_temp, __, __ = OSG_np.FCO(boundaries_new, t)
                F_trn += F_temp
                # print(OSG_model(x_orig))

            print(
                "Iteration "
                + str(iteration)
                + ", loss: "
                + str(all_loss)
                + ", F-score: "
                + str(F_trn)
            )
            
            # Save checkpoint periodically (BEFORE validation so validation script sees it)
            torch.save(OSG_model.state_dict(), "osg_model_checkpoint.pth")

            # --- VISUALIZATION EVERY 1 EPOCH (For testing) ---
            # Run for every epoch (including 0)
            if (iteration + 1) % 1 == 0:
                run_validation_check(iteration + 1)
            # ------------------------------------
            
            if all_loss < stop_param * first_loss:
                print(f"Stopping early as loss ({all_loss:.4f}) is < {stop_param*100}% of baseline ({first_loss:.4f}).")
                break
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user. Saving current model to osg_model_final.pth...")
        torch.save(OSG_model.state_dict(), "osg_model_final.pth")
        print("Model saved. Exiting gracefully.")
        return

    print("finished")
    torch.save(OSG_model.state_dict(), "osg_model_final.pth")
    print("Model saved to osg_model_final.pth")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--b_size", type=int, default=1)
    parser.add_argument("--n_iters", type=int, default=20) # Updated default to 20 epochs
    # parser.add_argument("--stop_param", type=float, default=0.75)
    parser.add_argument("--path", type=str, default="h5_visual") # Default to local folder

    args = parser.parse_args()

    # stop_param=-1.0 disables early stopping based on loss
    CLossTest(args, num_iters=args.n_iters, modality="visual", data_folder_path=args.path, stop_param=-1.0)
