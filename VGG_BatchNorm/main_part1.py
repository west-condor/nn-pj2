import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import numpy as np
import os
import random

from models.vgg import VGG_A, VGG_A_Dropout, VGG_A_BatchNorm, VGG_A_Light
from data.loaders import get_cifar_loader

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
home_path = os.path.dirname(os.getcwd())

figures_path = os.path.join(home_path, 'reports_part1', 'figures')
models_path = os.path.join(home_path, 'reports_part1', 'models')
os.makedirs(figures_path, exist_ok=True)
os.makedirs(models_path, exist_ok=True)

EPOCHS = 20
seed = 2020

def set_random_seeds(seed_value=seed):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != "cpu":
        torch.cuda.manual_seed_all(seed_value)

def get_accuracy(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            outputs = model(x)
            correct += (outputs.argmax(1) == y).sum().item()
            total += y.size(0)
    return correct / total

def train(model, optimizer, criterion, model_name):
    model.to(device)
    loss_curve = []
    acc_curve = []
    
    train_loader = get_cifar_loader(train=True, root=os.path.join(home_path, 'data'), num_workers=2)
    val_loader = get_cifar_loader(train=False, root=os.path.join(home_path, 'data'), num_workers=2)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        val_acc = get_accuracy(model, val_loader)
        loss_curve.append(avg_loss)
        acc_curve.append(val_acc)
        print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}")

    torch.save(model.state_dict(), os.path.join(models_path, f"{model_name}.pth"))
    return loss_curve, acc_curve

if __name__ == '__main__':
    set_random_seeds()

    print("\n--- 1. VGG_A ---")
    model_base = VGG_A()
    loss_base, acc_base = train(model_base, torch.optim.Adam(model_base.parameters(), lr=1e-3), 
                                nn.CrossEntropyLoss(), "vgg_base")

    print("\n--- 2. VGG_A_Dropout ---")
    model_drop = VGG_A_Dropout()
    loss_drop, acc_drop = train(model_drop, torch.optim.Adam(model_drop.parameters(), lr=1e-3), 
                                nn.CrossEntropyLoss(), "vgg_dropout")

    print("\n--- 3. VGG_A_Light (with different filters) ---")
    model_light = VGG_A_Light()
    loss_light, acc_light = train(model_light, torch.optim.Adam(model_light.parameters(), lr=1e-3), 
                                 nn.CrossEntropyLoss(), "vgg_light")

    print("\n--- 4. MSE Loss + L2 ---")
    model_mse = VGG_A()
    opt_mse = torch.optim.Adam(model_mse.parameters(), lr=1e-3, weight_decay=1e-4)
    def mse_loss(pred, y):
        y_onehot = torch.zeros_like(pred).to(device)
        y_onehot.scatter_(1, y.unsqueeze(1), 1)
        return nn.MSELoss()(pred, y_onehot)
    loss_mse, acc_mse = train(model_mse, opt_mse, mse_loss, "vgg_mse")

    print("\n--- 5. Tanh Activation ---")
    model_tanh = VGG_A()
    for m in model_tanh.modules():
        if isinstance(m, nn.ReLU):
            m.__class__ = nn.Tanh
    loss_tanh, acc_tanh = train(model_tanh, torch.optim.Adam(model_tanh.parameters(), lr=1e-3), 
                               nn.CrossEntropyLoss(), "vgg_tanh")

    print("\n--- 6. SGD Optimizer ---")
    model_sgd = VGG_A()
    loss_sgd, acc_sgd = train(model_sgd, torch.optim.SGD(model_sgd.parameters(), lr=1e-2, momentum=0.9), 
                             nn.CrossEntropyLoss(), "vgg_sgd")

    plt.figure(figsize=(10, 10))
    filters = model_base.features[0].weight.detach().cpu()
    for i in range(16):
        plt.subplot(4, 4, i+1)
        plt.imshow(filters[i, 0], cmap='gray')
        plt.axis('off')
    plt.savefig(os.path.join(figures_path, "conv_filters.png"), dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(16, 6))
    plt.subplot(1, 2, 1)
    plt.plot(loss_base, label='Base')
    plt.plot(loss_light, label='Light')
    plt.plot(loss_tanh, label='Tanh')
    plt.title('Train Loss Curve')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(acc_base, label='Base')
    plt.plot(acc_light, label='Light')
    plt.plot(acc_sgd, label='SGD')
    plt.title('Val Accuracy Curve')
    plt.legend()
    plt.savefig(os.path.join(figures_path, "train_curves.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.fill_between(range(len(loss_base)), np.minimum(loss_base, loss_light), 
                     np.maximum(loss_base, loss_light), alpha=0.4, label='Loss Landscape')
    plt.plot(loss_base, color='red', label='Base Loss')
    plt.title('Loss Landscape')
    plt.legend()
    plt.savefig(os.path.join(figures_path, "loss_landscape.png"), dpi=300)
    plt.close()
