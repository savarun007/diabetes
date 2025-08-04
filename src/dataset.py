import torch
from torch.utils.data import Dataset

class DiabetesDataset(Dataset):
    """Custom Dataset for the diabetes data."""
    
    def __init__(self, X_tensor, y_tensor):
        """
        Args:
            X_tensor (torch.Tensor): The feature tensors.
            y_tensor (torch.Tensor): The target tensors.
        """
        self.X = X_tensor
        self.y = y_tensor

    def __len__(self):
        """Returns the total number of samples."""
        return len(self.X)

    def __getitem__(self, idx):
        """Returns a single sample from the dataset at the given index."""
        return self.X[idx], self.y[idx]