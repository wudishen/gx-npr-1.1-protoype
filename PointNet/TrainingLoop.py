import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import Bezier2DPredictor as bp
import ProjectedBezierDataset as ds
from tqdm import tqdm
import os

# ================================================
#  Assuming you already have:
#  - model = Bezier2DPredictor(max_control_points=40)
#  - train_loader: DataLoader
#  - val_loader: DataLoader (optional but recommended)
#  - device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ================================================

def train_bezier_predictor(
    model,
    train_loader,
    val_loader=None,
    epochs=120,
    lr=0.001,
    weight_decay=1e-5,
    checkpoint_dir="checkpoints",
    save_every=10,
    device="cuda"
):
    """
    Simple but solid training loop for 2D Bezier control points regression
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Loss functions
    mse_loss = nn.MSELoss(reduction='none')     # point-wise
    l1_loss  = nn.L1Loss(reduction='none')

    # Optimizer & scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=1e-6
    )

    # Create checkpoint folder
    os.makedirs(checkpoint_dir, exist_ok=True)

    best_val_loss = float('inf')

    print(f"Starting training on {device} | Dataset size: {len(train_loader.dataset)}")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_count = 0

        # Progress bar for each epoch
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for batch in pbar:
            points_2d = batch['points_2d'].to(device)      # [B, N, 2]
            gt_controls = batch['controls'].to(device)     # [B, max_m, 2]
            mask = batch['mask'].to(device)                # [B, max_m]  1=valid, 0=padded

            optimizer.zero_grad()

            # Forward
            pred_controls = model(points_2d)               # [B, max_m, 2]

            # Compute masked loss
            diff = mse_loss(pred_controls, gt_controls)    # [B, max_m, 2]
            masked_diff = diff * mask.unsqueeze(-1)        # zero out padded
            loss = masked_diff.mean()                      # average over valid points

            # Optional: stronger penalty on L1 for outlier control points
            # l1 = l1_loss(pred_controls, gt_controls)
            # loss = 0.7 * loss + 0.3 * (l1 * mask.unsqueeze(-1)).mean()

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * points_2d.size(0)
            train_count += points_2d.size(0)

            pbar.set_postfix({'loss': f"{loss.item():.6f}"})

        train_loss /= train_count
        scheduler.step()

        # Validation (optional)
        val_loss_str = ""
        if val_loader is not None:
            val_loss = validate(model, val_loader, device, mse_loss, mask_aware=True)
            val_loss_str = f" | Val loss: {val_loss:.6f}"

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), os.path.join(checkpoint_dir, "best_model.pt"))
                print(f"  → New best model saved! (val_loss: {val_loss:.6f})")

        # Print epoch summary
        print(f"Epoch [{epoch:3d}/{epochs}]  Train loss: {train_loss:.6f}{val_loss_str}")

        # Regular checkpoint
        if epoch % save_every == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': train_loss,
            }, os.path.join(checkpoint_dir, f"epoch_{epoch:03d}.pt"))

    print("Training finished!")
    torch.save(model.state_dict(), os.path.join(checkpoint_dir, "final_model.pt"))
    return model


@torch.no_grad()
def validate(model, val_loader, device, criterion, mask_aware=True):
    model.eval()
    total_loss = 0.0
    total_count = 0

    for batch in val_loader:
        points_2d = batch['points_2d'].to(device)
        gt_controls = batch['controls'].to(device)
        mask = batch.get('mask', None)

        if mask is not None:
            mask = mask.to(device)

        pred = model(points_2d)

        if mask_aware and mask is not None:
            diff = criterion(pred, gt_controls)
            masked_diff = diff * mask.unsqueeze(-1)
            loss = masked_diff.mean()
        else:
            loss = criterion(pred, gt_controls)

        total_loss += loss.item() * points_2d.size(0)
        total_count += points_2d.size(0)

    return total_loss / total_count if total_count > 0 else float('inf')


# ================================================
#   Example usage:
# ================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = bp.Bezier2DPredictor(max_control_points=4).to(device)

    # Create datasets
    train_dataset = ds.ProjectedBezierDataset(root_dir="dataset/train")
    val_dataset   = ds.ProjectedBezierDataset(root_dir="dataset/val")
    
    # Assume you have these
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,          # adjust based on your GPU memory (16–64 is common)
        shuffle=True,
        num_workers=4,          # increase if you have fast SSD (up to 8–16)
        pin_memory=True,        # faster transfer to GPU
        drop_last=True          # avoid small incomplete batches
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    train_bezier_predictor(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=150,
        lr=0.0008,
        checkpoint_dir="./checkpoints/bezier_silhouette",
        save_every=15
    )
