
import torch
import torch.nn as nn

# 1. Define the neural network
class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)


# 2. Training data
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y = torch.tensor([[2.0], [4.0], [6.0], [8.0]])

# 3. Create the model
model = LinearModel()

# 4. Define loss function and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# 5. Training loop
for epoch in range(1000):

    # Make predictions
    prediction = model(x)

    # Calculate loss
    loss = criterion(prediction, y)

    # Calculate gradients and update parameters
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch {epoch + 1}, "
            f"Loss: {loss.item():.4f}"
        )

# 6. Test the trained model
test_input = torch.tensor([[5.0]])

with torch.no_grad():
    result = model(test_input)

print("\nFinal prediction:", result.item())
print("Learned weight:", model.linear.weight.item())
print("Learned bias:", model.linear.bias.item())
