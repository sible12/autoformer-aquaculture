# train.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_dataloaders
from model import AutoformerClassifier
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'✅ Using device: {device}')

csv_path = 'value.csv'
batch_size = 32
epochs = 50
lr = 1e-3
input_dim = 4
d_model = 64
num_classes = 4

train_loader, val_loader = get_dataloaders(csv_path, batch_size)

model = AutoformerClassifier(input_dim, d_model, num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

if not os.path.exists('saved_models'):
    os.makedirs('saved_models')

train_losses, val_losses, train_accs, val_accs = [], [], [], []
best_acc = 0

for epoch in range(1, epochs+1):
    model.train()
    train_loss, correct, total = 0, 0, 0
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        # 构造与X对应的时间特征张量，形状与X匹配
        X_mark = torch.zeros(X.size(0), X.size(1), 4 , dtype=torch.long).to(device)

        logits = model(X, X_mark)

        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * y.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    train_acc = correct / total
    train_losses.append(train_loss / total)
    train_accs.append(train_acc)

    model.eval()
    val_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for X, y in val_loader:
            X, y = X.to(device), y.to(device)
            X_mark = torch.zeros(X.size(0), X.size(1), 4, dtype=torch.long).to(device)
            logits = model(X, X_mark)
            loss = criterion(logits, y)
            val_loss += loss.item() * y.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    val_acc = correct / total
    val_losses.append(val_loss / total)
    val_accs.append(val_acc)

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), 'saved_models/best_model.pth')
        print(f'💾 Saved best model at epoch {epoch} with Val Acc: {val_acc:.4f}')

    print(f'Epoch {epoch}/{epochs} | Train Loss: {train_losses[-1]:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_losses[-1]:.4f} | Val Acc: {val_acc:.4f}')

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(train_losses, label='Train')
plt.plot(val_losses, label='Val')
plt.title('Loss')
plt.legend()
plt.subplot(1,2,2)
plt.plot(train_accs, label='Train')
plt.plot(val_accs, label='Val')
plt.title('Accuracy')
plt.legend()
plt.savefig('training_curves.png')
print('📈 Training curves saved as training_curves.png')
