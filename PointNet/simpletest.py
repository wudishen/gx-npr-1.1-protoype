import torch
import matplotlib.pyplot as plt
from Bezier2DPredictor import Bezier2DPredictor

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Bezier2DPredictor(max_control_points=4).to(device)
model.load_state_dict(torch.load("checkpoints/bezier_silhouette/best_model.pt"))
model.eval()

# Load one test sample
test_file = "dataset/val/000185.pt"  # ← your test file
sample = torch.load(test_file, weights_only=False)

points_2d = sample['points_2d'].unsqueeze(0).to(device)     # [1, N, 2]
gt_controls = sample['controls'].cpu()                      # [40, 2] ground truth
mask = sample['mask'].bool()                                # [40] mask

with torch.no_grad():
    pred_controls = model(points_2d).squeeze(0).cpu()       # [40, 2]

# Filter valid ones (for both predicted and ground-truth)
valid_mask = mask
gt_valid = gt_controls[valid_mask]
pred_valid = pred_controls[valid_mask]

print(f"Ground-truth has {len(gt_valid)} control points")
print(f"Model predicted {len(pred_valid)} control points")

# ── Plot ──
plt.figure(figsize=(10, 10))

# Input points
plt.scatter(points_2d.squeeze(0).cpu()[:, 0], points_2d.squeeze(0).cpu()[:, 1],
            s=5, c='blue', label='Input projected points', alpha=0.5)

# Predicted controls (all)
plt.scatter(pred_controls[:, 0], pred_controls[:, 1],
            s=80, c='red', marker='x', label='Predicted (all)')

# Predicted valid controls
plt.scatter(pred_valid[:, 0], pred_valid[:, 1],
            s=140, facecolors='none', edgecolors='lime', linewidths=2.5,
            label='Predicted valid')

# ── NEW: Add ground-truth (actual) control points ──
plt.scatter(gt_controls[:, 0], gt_controls[:, 1],
            s=100, c='orange', marker='o', label='Ground-truth (all)')

plt.scatter(gt_valid[:, 0], gt_valid[:, 1],
            s=160, c='purple', marker='*', edgecolors='black', linewidths=1.5,
            label='Ground-truth valid (actual data)')

plt.title("Model Prediction vs Ground-Truth Control Points")
plt.xlabel("X (screen)")
plt.ylabel("Y (screen)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.gca().invert_yaxis()           # usually needed for screen coordinates
plt.axis('equal')
plt.tight_layout()
plt.show()