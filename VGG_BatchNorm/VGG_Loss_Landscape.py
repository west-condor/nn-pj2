import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os
import random
from tqdm import tqdm as tqdm
from IPython import display

from models.vgg import VGG_A
from models.vgg import VGG_A_BatchNorm
from data.loaders import get_cifar_loader

# ## Constants (parameters) initialization
device_id = [0,1,2,3]
num_workers = 4
batch_size = 128

# add our package dir to path 
module_path = os.path.dirname(os.getcwd())
home_path = module_path
figures_path = os.path.join(home_path, 'reports', 'figures')
models_path = os.path.join(home_path, 'reports', 'models')

# Make sure you are using the right device.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))

os.makedirs(figures_path, exist_ok=True)
os.makedirs(models_path, exist_ok=True)

# Initialize your data loader and
# make sure that dataloader works
# as expected by observing one
# sample from it.
train_loader = get_cifar_loader(train=True)
val_loader = get_cifar_loader(train=False)
for X,y in train_loader:
    ## --------------------
    # Add code as needed
    #
    #
    #
    #
    ## --------------------
    break

# This function is used to calculate the accuracy of model classification
def get_accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            outputs = model(x)
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
    return correct / total

# Set a random seed to ensure reproducible results
def set_random_seeds(seed_value=0, device='cpu'):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu': 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# We use this function to complete the entire
# training process. In order to plot the loss landscape,
# you need to record the loss value of each step.
# Of course, as before, you can test your model
# after drawing a training round and save the curve
# to observe the training
def train(model, optimizer, criterion, train_loader, val_loader, scheduler=None, epochs_n=100, best_model_path=None):
    model.to(device)
    learning_curve = [np.nan] * epochs_n
    train_accuracy_curve = [np.nan] * epochs_n
    val_accuracy_curve = [np.nan] * epochs_n
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0

    batches_n = len(train_loader)
    losses_list = []
    grads = []
    for epoch in tqdm(range(epochs_n), unit='epoch'):
        if scheduler is not None:
            scheduler.step()
        model.train()

        loss_list = []  # use this to record the loss value of each step
        grad = []  # use this to record the loss gradient of each step
        learning_curve[epoch] = 0  # maintain this to plot the training curve

        for data in train_loader:
            x, y = data
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)
            # You may need to record some variable values here
            # if you want to get loss gradient, use
            # grad = model.classifier[4].weight.grad.clone()
            ## --------------------
            # Add your code
            loss_list.append(loss.item())
            learning_curve[epoch] += loss.item()
            ## --------------------

            loss.backward()
            optimizer.step()

        losses_list.append(loss_list)
        grads.append(grad)
        display.clear_output(wait=True)
        f, axes = plt.subplots(1, 2, figsize=(15, 3))

        learning_curve[epoch] /= batches_n
        axes[0].plot(learning_curve)

        # Test your model and save figure here (not required)
        # remember to use model.eval()
        ## --------------------
        # Add code as needed
        train_accuracy_curve[epoch] = get_accuracy(model, train_loader, device)
        val_accuracy_curve[epoch] = get_accuracy(model, val_loader, device)
        axes[1].plot(val_accuracy_curve[:epoch+1], label='Val Acc')
        axes[1].legend()
        plt.savefig(os.path.join(figures_path, f'training_epoch_{epoch+1}.png'))
        plt.close()

        if val_accuracy_curve[epoch] > max_val_accuracy:
            max_val_accuracy = val_accuracy_curve[epoch]
            max_val_accuracy_epoch = epoch
            if best_model_path is not None:
                torch.save(model.state_dict(), best_model_path)

        print(f'Epoch {epoch+1}/{epochs_n}')
        print(f'Train Loss: {learning_curve[epoch]:.4f} | Train Acc: {train_accuracy_curve[epoch]:.4f} | Val Acc: {val_accuracy_curve[epoch]:.4f}')
        print(f'Best Val Acc: {max_val_accuracy:.4f} at Epoch {max_val_accuracy_epoch+1}')
        ## --------------------

    return losses_list, learning_curve, train_accuracy_curve, val_accuracy_curve

# Train your model
# feel free to modify
epo = 20
loss_save_path = models_path
grad_save_path = models_path

learning_rates = [1e-4, 5e-4, 1e-3, 2e-3]
criterion = nn.CrossEntropyLoss()

print("=== Training VGG-A without BN ===")
vgg_a_all_losses = []
for lr in learning_rates:
    print(f"\nTraining with lr = {lr}")
    set_random_seeds(seed_value=2020, device=device)
    model = VGG_A()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_model_path = os.path.join(models_path, f'vgg_a_lr_{lr}.pth')
    losses_list, _, _, _ = train(model, optimizer, criterion, train_loader, val_loader, epochs_n=epo, best_model_path=best_model_path)
    # 展平为每步的loss
    step_losses = [loss for epoch_losses in losses_list for loss in epoch_losses]
    vgg_a_all_losses.append(step_losses)
    np.savetxt(os.path.join(loss_save_path, f'vgg_a_loss_lr_{lr}.txt'), step_losses, fmt='%.6f')

print("\n=== Training VGG-A with BN ===")
vgg_a_bn_all_losses = []
for lr in learning_rates:
    print(f"\nTraining with lr = {lr}")
    set_random_seeds(seed_value=2020, device=device)
    model = VGG_A_BatchNorm()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_model_path = os.path.join(models_path, f'vgg_a_bn_lr_{lr}.pth')
    losses_list, _, _, _ = train(model, optimizer, criterion, train_loader, val_loader, epochs_n=epo, best_model_path=best_model_path)
    # 展平为每步的loss
    step_losses = [loss for epoch_losses in losses_list for loss in epoch_losses]
    vgg_a_bn_all_losses.append(step_losses)
    np.savetxt(os.path.join(loss_save_path, f'vgg_a_bn_loss_lr_{lr}.txt'), step_losses, fmt='%.6f')

# Maintain two lists: max_curve and min_curve,
# select the maximum value of loss in all models
# on the same step, add it to max_curve, and
# the minimum value to min_curve
min_curve = []
max_curve = []
## --------------------
# Add your code
vgg_a_all_losses_np = np.array(vgg_a_all_losses)
vgg_a_min = np.min(vgg_a_all_losses_np, axis=0)
vgg_a_max = np.max(vgg_a_all_losses_np, axis=0)

vgg_a_bn_all_losses_np = np.array(vgg_a_bn_all_losses)
vgg_a_bn_min = np.min(vgg_a_bn_all_losses_np, axis=0)
vgg_a_bn_max = np.max(vgg_a_bn_all_losses_np, axis=0)
## --------------------

# Use this function to plot the final loss landscape,
# fill the area between the two curves can use plt.fill_between()
def plot_loss_landscape():
    ## --------------------
    # Add your code
    plt.figure(figsize=(12, 6))
    plt.fill_between(range(len(vgg_a_min)), vgg_a_min, vgg_a_max, color='green', alpha=0.3, label='VGG-A (No BN)')
    plt.fill_between(range(len(vgg_a_bn_min)), vgg_a_bn_min, vgg_a_bn_max, color='red', alpha=0.3, label='VGG-A (With BN)')
    plt.xlabel('Training Step')
    plt.ylabel('Loss')
    plt.title('Loss Landscape Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(figures_path, 'loss_landscape.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nLoss landscape figure saved to {os.path.join(figures_path, 'loss_landscape.png')}")
    ## --------------------
    pass

plot_loss_landscape()
