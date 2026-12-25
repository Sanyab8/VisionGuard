import torch
from torch import nn
from dataset import load_batch
from torch.utils.data import TensorDataset, DataLoader

x_train, y_train = load_batch("data_batch_1")
x_test, y_test = load_batch("test_batch")

x_train = torch.tensor(x_train, dtype=torch.float32) / 255.0
x_test = torch.tensor(x_test, dtype=torch.float32) / 255.0

y_train = torch.tensor(y_train == 9, dtype=torch.long)
y_test = torch.tensor(y_test == 9, dtype=torch.long)

x_train = x_train.reshape(-1, 3, 32, 32)
x_test = x_test.reshape(-1, 3, 32, 32)

print(x_train.shape)
print(x_test.shape)

conv = nn.Conv2d(
    in_channels=3,
    out_channels=16,
    kernel_size=3,
    stride=1,
    padding=1    
)

model = nn.Sequential(
    nn.Conv2d(3,16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(16,32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Flatten(),
    nn.LazyLinear(2)
)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

train_data = TensorDataset(x_train, y_train)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

model.train()

for epoch in range(20):
    total_loss = 0.0

    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()

        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch_x)

    print("Epoch:", epoch + 1,
          "Loss:", total_loss / len(train_data))

model.eval()

with torch.no_grad():
    logits = model(x_test)
    predictions = torch.argmax(logits, dim=1)

    accuracy = (predictions == y_test).float().mean().item()

print("CNN Test Accuracy:", accuracy * 100, "%")