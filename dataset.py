# dataset.py
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

class AquacultureDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        data = df.values
        X = data[:, :-1]
        y = data[:, -1]
        self.X = torch.tensor(X, dtype=torch.float32).reshape(-1, 6, 4)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def get_dataloaders(csv_path, batch_size=32, split=0.8):
    dataset = AquacultureDataset(csv_path)
    n_train = int(len(dataset) * split)
    n_val = len(dataset) - n_train
    train_set, val_set = torch.utils.data.random_split(dataset, [n_train, n_val])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
