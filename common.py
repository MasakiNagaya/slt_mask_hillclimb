import torch
import torch.nn as nn
import torch.nn.init as init
from torchvision import datasets, transforms
import pandas as pd
import os

# --- モデル定義 ---
class MNIST_FC(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 300), nn.ReLU(),
            nn.Linear(300, 100), nn.ReLU(),
            nn.Linear(100, 10)
        )

    def forward(self, x):
        return self.features(x)

def get_model(name):
    if name == 'mnist_fc': return MNIST_FC()
    # 必要に応じてConv4, Conv6を追加
    else: raise ValueError(f"Unknown model: {name}")

# --- データローダー ---
def get_dataloader(model_name, batch_size=64):
    if 'mnist' in model_name:
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    else:
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        dataset = datasets.CIFAR10('./data', train=True, download=True, transform=transform)
        test_dataset = datasets.CIFAR10('./data', train=False, transform=transform)
    
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

# --- 評価関数 ---
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    correct = 0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    return total_loss / len(loader), 100. * correct / len(loader.dataset)

# --- CSV保存 ---
def save_log(history, filename):
    df = pd.DataFrame(history)
    df.to_csv(filename, index=False)
    print(f"Log saved to {filename}")