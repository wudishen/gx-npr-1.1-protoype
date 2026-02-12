import os
import torch
from torch.utils.data import Dataset

class ProjectedBezierDataset(Dataset):
    """
    Dataset that loads individual .pt files from a directory.
    Each .pt file should contain a dict with:
        'points_2d': torch.Tensor [N, 2]
        'controls':  torch.Tensor [max_control_points, 2]
        'mask':      torch.Tensor [max_control_points]
    """
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (str): Path to folder containing .pt files
            transform: Optional callable for data augmentation (applied to points_2d only)
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # Collect all .pt files
        self.file_list = sorted([
            f for f in os.listdir(root_dir)
            if f.lower().endswith('.pt')
        ])
        
        if not self.file_list:
            raise ValueError(f"No .pt files found in directory: {root_dir}")
        
        print(f"Dataset initialized with {len(self.file_list)} samples from {root_dir}")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = os.path.join(self.root_dir, self.file_list[idx])
        
        try:
            data = torch.load(file_path, weights_only=False)
        except Exception as e:
            raise RuntimeError(f"Failed to load {file_path}: {e}")

        points = data['points_2d']
        controls = data['controls']
        mask = data['mask']

        # Optional augmentation (only on points_2d)
        if self.transform is not None:
            points = self.transform(points)

        # Ensure float32 (very common & safe)
        points = points.float()
        controls = controls.float()
        mask = mask.float()

        return {
            'points_2d': points,
            'controls': controls,
            'mask': mask,
            # Optional: useful for debugging
            # 'filename': self.file_list[idx],
            # 'index': idx
        }