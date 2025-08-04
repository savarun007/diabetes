import torch
import torch.nn as nn

class MLP(nn.Module):
    """A simple Multi-Layer Perceptron model."""

    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        """
        Args:
            input_size (int): The number of input features.
            hidden_size1 (int): The number of neurons in the first hidden layer.
            hidden_size2 (int): The number of neurons in the second hidden layer.
            output_size (int): The number of output neurons.
        """
        super(MLP, self).__init__()
        
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size1),
            nn.ReLU(),
            nn.Linear(hidden_size1, hidden_size2),
            nn.ReLU(),
            nn.Linear(hidden_size2, output_size),
            nn.Sigmoid()
        )

    def forward(self, x):
        """Defines the forward pass of the model."""
        return self.layers(x)