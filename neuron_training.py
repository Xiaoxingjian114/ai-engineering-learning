import torch

# 1. Training data
x = torch.tensor([1.0, 2.0, 3.0, 4.0])
y = torch.tensor([2.0, 4.0, 6.0, 8.0])

# 2. Initialize parameters
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

# 3. Create optimizer
optimizer = torch.optim.SGD([w, b], lr=0.01)

# 4. Training loop
for epoch in range(1000):

    # Prediction
    prediction = w * x + b

    # Calculate loss
    loss = ((prediction - y) ** 2).mean()

    # Clear old gradients
    optimizer.zero_grad()

    # Calculate gradients
    loss.backward()

    # Update parameters
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch {epoch + 1}, "
            f"Loss: {loss.item():.4f}, "
            f"Weight: {w.item():.4f}, "
            f"Bias: {b.item():.4f}"
        )

print("\nFinal prediction:")
print(w.item() * 5 + b.item())