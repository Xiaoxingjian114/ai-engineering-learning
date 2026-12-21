
import torch
import torch.nn as nn

# 1. Define a neural network
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        # Input layer to hidden layer
        self.hidden = nn.Linear(1, 4)

        # Hidden layer to output layer
        self.output = nn.Linear(4, 1)

    def forward(self, x):
        x = self.hidden(x)
        x = torch.relu(x)
        x = self.output(x)
        return x


# 2. Create the model
model = NeuralNetwork()

# 3. Give the model an input
x = torch.tensor([[3.0]])

# 4. Make a prediction
prediction = model(x)

print("Prediction:", prediction.item())
print("\nModel structure:")
print(model)
