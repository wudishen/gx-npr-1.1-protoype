import torch
import torch.nn as nn


class Bezier2DPredictor(nn.Module):
    """
    Simple PointNet-style architecture for predicting 2D Bezier curve control points
    from a variable set of 2D projected points.
    
    Input:  [batch_size, num_points, 2]   → projected 2D coordinates (u,v)
    Output: [batch_size, max_control_points, 2]  → predicted control points (padded)
    """
    def __init__(self, max_control_points=40, feature_dim=512):
        super(Bezier2DPredictor, self).__init__()
        
        self.max_control_points = max_control_points
        
        # Per-point feature extraction (shared MLP)
        self.embed = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, feature_dim),
            nn.ReLU(),
        )
        
        # Global context / aggregation path
        self.global_context = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        
        # Final regression head
        self.head = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, max_control_points * 2),
        )

    def forward(self, x):
        """
        Args:
            x: torch.Tensor [B, N, 2] - batch of 2D point sets
            
        Returns:
            torch.Tensor [B, max_control_points, 2] - predicted control points
        """
        # x shape: [B, N, 2]
        
        # 1. Extract per-point features
        feat = self.embed(x)                    # [B, N, feature_dim]
        
        # 2. Global max pooling (permutation invariant)
        global_feat = torch.max(feat, dim=1)[0] # [B, feature_dim]
        
        # 3. Process global context
        context = self.global_context(global_feat)  # [B, 128]
        
        # 4. Predict all control points at once
        out = self.head(context)                # [B, max_control_points * 2]
        
        # Reshape to [B, num_points, 2]
        out = out.view(-1, self.max_control_points, 2)
        
        return out


# ──────────────────────────────────────────────────────────────────────────────
#                  Example instantiation & usage
# ──────────────────────────────────────────────────────────────────────────────
"""
if __name__ == "__main__":
    # Quick test
    model = Bezier2DPredictor(max_control_points=40)
    
    # Dummy input: batch of 32 point clouds, each with 512 projected 2D points
    dummy_input = torch.randn(32, 512, 2)
    
    with torch.no_grad():
        output = model(dummy_input)
    
    print("Input shape:     ", dummy_input.shape)      # [32, 512, 2]
    print("Output shape:    ", output.shape)            # [32, 40, 2]
    print("Total parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
"""