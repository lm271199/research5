# -*- coding: utf-8 -*-
"""
MNIST + LeNet-5(sigmoid) —— 用户原始代码的可运行版本

相对原代码只做了 4 处必要适配/修正（其余网络结构、超参、训练流程保持原样）：
  1) matplotlib 使用 Agg 后端并把 plt.show() 改为保存图片，便于在无界面环境查看结果；
  2) 增加随机种子与计时、参数量、最佳/最终准确率等运行信息；
  3) 测试 loss 用 len(testloader) 平均，避免依赖循环残留变量 batch_idx；
  4) 特征图可视化：同时输出「原代码逻辑」与「与 forward 一致的修正逻辑」两行做对照。
     原代码注释掉了 conv1 之后的 avg_pool2d，导致 conv2 输入是 28x28 而不是网络真实的
     14x14，最终 conv2 特征图是 12x12 而不是注释里写的 5x5。

用法: python mnist_lenet.py
"""
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
OUT_DIR = os.path.join(ROOT, 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

# ============ 超参数与数据加载 ============
batch_size = 512
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(42)
if device.type == 'cuda':
    torch.cuda.manual_seed_all(42)

print('torch version :', torch.__version__)
print('device        :', device)
print('downloading / loading MNIST ...', flush=True)

trainloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=True, download=True,
                   transform=transforms.Compose([transforms.ToTensor()])),
    batch_size=batch_size, shuffle=True)

testloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=False, download=True,
                   transform=transforms.Compose([transforms.ToTensor()])),
    batch_size=batch_size, shuffle=True)


# ============ 网络结构（与原代码一致） ============
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(5 * 5 * 16, 120)
        self.fc2 = nn.Linear(120, 84)
        self.clf = nn.Linear(84, 10)

    def forward(self, x):
        x = self.conv1(x)                             # (B, 6, 28, 28)
        x = torch.sigmoid(x)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)  # (B, 6, 14, 14)
        x = self.conv2(x)                             # (B, 16, 10, 10)
        x = torch.sigmoid(x)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)  # (B, 16, 5, 5)
        x = x.view(x.size(0), -1)                     # (B, 400)
        x = self.fc1(x)
        x = torch.sigmoid(x)
        x = self.fc2(x)
        x = torch.sigmoid(x)
        x = self.clf(x)
        return x


model = Net().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-2)
print(model)
print('trainable params:', sum(p.numel() for p in model.parameters()))


# ============ 训练与测试 ============
epochs = 30
accs, losses = [], []
t0 = time.time()

for epoch in range(epochs):
    model.train()
    for batch_idx, (x, y) in enumerate(trainloader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct = 0
    testloss = 0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(testloader):
            x, y = x.to(device), y.to(device)
            out = model(x)
            testloss += F.cross_entropy(out, y).item()
            pred = out.max(dim=1, keepdim=True)[1]
            correct += pred.eq(y.view_as(pred)).sum().item()

    acc = correct / len(testloader.dataset)
    testloss = testloss / len(testloader)
    accs.append(acc)
    losses.append(testloss)
    print('epoch:{:2d} loss:{:.4f} acc:{:.4f}  ({:.1f}s)'.format(
        epoch, testloss, acc, time.time() - t0), flush=True)

print('total train time: {:.1f}s'.format(time.time() - t0))
print('best  acc: {:.4f} @ epoch {}'.format(max(accs), int(np.argmax(accs))))
print('final acc: {:.4f}  final loss: {:.4f}'.format(accs[-1], losses[-1]))


# ============ 特征图可视化 ============
# x 是测试循环最后一个 batch（与原代码一致），已在 device 上
model.eval()
with torch.no_grad():
    logits = model(x)
    preds = logits.argmax(dim=1)

    # --- 原代码逻辑：conv1 之后没有池化就送进 conv2 ---
    feature1 = torch.sigmoid(model.conv1(x))                 # (B, 6, 28, 28)
    feature2 = torch.sigmoid(model.conv2(feature1))          # (B, 16, 24, 24)
    feature2_orig = F.avg_pool2d(feature2, 2, 2)             # (B, 16, 12, 12)

    # --- 修正逻辑：严格复现 forward 中的 conv1->sigmoid->pool->conv2->sigmoid->pool ---
    f1_fixed = torch.sigmoid(model.conv1(x))                 # (B, 6, 28, 28)
    p1 = F.avg_pool2d(f1_fixed, 2, 2)                        # (B, 6, 14, 14)
    f2_raw = torch.sigmoid(model.conv2(p1))                  # (B, 16, 10, 10)
    p2 = F.avg_pool2d(f2_raw, 2, 2)                          # (B, 16, 5, 5)

print('feature shapes:')
print('  input              :', tuple(x.shape))
print('  conv1 (display)    :', tuple(feature1.shape))
print('  conv2 original code:', tuple(feature2_orig.shape))
print('  conv2 fixed        :', tuple(p2.shape))

n = 5
img = x.detach().cpu().numpy()[:n]
f1 = feature1.detach().cpu().numpy()[:n]
f2_orig = feature2_orig.detach().cpu().numpy()[:n]
f2_fixed = p2.detach().cpu().numpy()[:n]
labels = y.detach().cpu().numpy()[:n]
guesses = preds.detach().cpu().numpy()[:n]

rows = [
    ('input (28x28)', img),
    ('conv1 sigmoid (28x28)', f1),
    ('conv2 original (12x12)', f2_orig),
    ('conv2 fixed (5x5)', f2_fixed),
]
fig, axes = plt.subplots(len(rows), n, figsize=(12, 8.5))
for i in range(n):
    for r, (name, arr) in enumerate(rows):
        axes[r, i].imshow(arr[i].sum(0), cmap='gray')
        axes[r, i].axis('off')
        if r == 0:
            axes[r, i].set_title('true={} pred={}'.format(labels[i], guesses[i]), fontsize=10)
        if i == 0:
            axes[r, i].text(-0.12, 0.5, name, transform=axes[r, i].transAxes,
                            rotation=90, va='center', ha='right', fontsize=10)
fig.suptitle('MNIST feature maps: original code vs. forward-consistent (sum over channels)',
             fontsize=12)
plt.tight_layout(rect=[0.08, 0, 1, 0.96])
fig.savefig(os.path.join(OUT_DIR, 'feature_maps.png'), dpi=150)
plt.close(fig)

# ============ 训练曲线 ============
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(range(1, epochs + 1), losses, marker='o', ms=3, color='#d62728')
ax[0].set_xlabel('epoch'); ax[0].set_ylabel('test loss'); ax[0].set_title('Test cross-entropy')
ax[1].plot(range(1, epochs + 1), [a * 100 for a in accs], marker='o', ms=3, color='#1f77b4')
ax[1].set_xlabel('epoch'); ax[1].set_ylabel('accuracy (%)'); ax[1].set_title('Test accuracy')
for a in ax:
    a.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'training_curve.png'), dpi=150)
plt.close(fig)

print('saved:', os.path.join(OUT_DIR, 'feature_maps.png'))
print('saved:', os.path.join(OUT_DIR, 'training_curve.png'))
print('DONE')
