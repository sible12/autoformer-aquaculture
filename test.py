# test.py
import torch
from dataset import get_dataloaders
from model import AutoformerClassifier

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'✅ Using device: {device}')

csv_path = 'value.csv'
batch_size = 32
input_dim = 4
d_model = 64
num_classes = 4

_, val_loader = get_dataloaders(csv_path, batch_size)

model = AutoformerClassifier(input_dim, d_model, num_classes).to(device)
model.load_state_dict(torch.load('saved_models/best_model.pth'))
model.eval()

correct, total = 0, 0
with torch.no_grad():
    for X, y in val_loader:
        X, y = X.to(device), y.to(device)

        # 👇 构造时间特征张量
        X_mark = torch.zeros(X.size(0), X.size(1), 4, dtype=torch.long).to(device)

        logits = model(X, X_mark)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)

print(f'📊 Best model accuracy on validation set: {correct/total:.4f}')
