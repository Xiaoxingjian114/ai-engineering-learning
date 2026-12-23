import torch
import torch.nn as nn

# Training data
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y = torch.tensor([[2.0], [4.0], [6.0], [8.0]])

print("Input:")
print(x)

print("\nCorrect output:")
print(y)

# Define the neural network
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.hidden = nn.Linear(1, 4)
        self.output = nn.Linear(4, 1)

    def forward(self, x):
        x = self.hidden(x)
        x = torch.relu(x)
        x = self.output(x)
        return x


# Create the model
model = NeuralNetwork()

print("\nModel structure:")
print(model)

# Make predictions
prediction = model(x)

print("\nInitial prediction:")
print(prediction)

# Calculate loss
criterion = nn.MSELoss()
# Create optimizer
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

loss = criterion(prediction, y)

print("\nInitial loss:")
print(loss.item())

# Training loop
for epoch in range(1000):

    prediction = model(x)

    loss = criterion(prediction, y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

# Test the trained model
test_input = torch.tensor([[5.0]])

with torch.no_grad():
    result = model(test_input)

print("\nTest input:", test_input.item())
print("Predicted output:", result.item())
print("Correct output:", 10.0)