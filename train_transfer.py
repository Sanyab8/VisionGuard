import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from dataset import load_batch

x_train, y_train = load_batch("data_batch_1")
x_test, y_test = load_batch("test_batch")

x_train = torch.tensor(x_train, dtype=torch.float32) / 255.0
x_test = torch.tensor(x_test, dtype=torch.float32) / 255.0

y_train = torch.tensor(y_train == 9, dtype=torch.long)
y_test = torch.tensor(y_test == 9, dtype=torch.long)

x_train = x_train.reshape(-1, 3, 32, 32)
x_test = x_test.reshape(-1, 3, 32, 32)

weights = MobileNet_V3_Small_Weights.DEFAULT
model = mobilenet_v3_small(weights=weights)

for param in model.parameters():
    param.requires_grad = False

in_features = model.classifier[-1].in_features
model.classifier[-1] = nn.Linear(in_features, 2)

preprocess = weights.transforms()

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.classifier[-1].parameters(), lr=0.001
)

train_data = TensorDataset(x_train, y_train)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

model.eval()

for epoch in range(3):
    total_loss = 0.0

    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()

        logits = model(preprocess(batch_x))
        loss = criterion(logits, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch_x)

    print("Epoch:", epoch + 1,
          "Loss:", total_loss / len(train_data))

test_data = TensorDataset(x_test, y_test)

test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

model.eval()
correct = 0

with torch.no_grad():
    for batch_x, batch_y in test_loader:
        logits = model(preprocess(batch_x))

        predictions = torch.argmax(logits, dim=1)

        correct += (predictions == batch_y).sum().item()

accuracy = correct / len(test_data)

print("Transfer Learning Accuracy:", accuracy * 100, "%")