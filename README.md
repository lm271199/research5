# MNIST 手写数字识别与特征图可视化

用 PyTorch 搭一个简单的卷积网络完成 MNIST 手写数字分类，并画出卷积层特征图。训练 30 轮，测试准确率约 98.7%。

![原图、conv1 与 conv2 特征图](assets/feature_maps.png)

## 运行

环境：Python 3.13，依赖 `torch`、`torchvision`、`matplotlib`、`numpy`。脚本会自动选择 CPU 或 GPU。

```bash
pip install torch torchvision matplotlib numpy
python mnist_lenet.py
```

MNIST 会在首次运行时自动下载到 `data/`。脚本依次完成数据加载、30 轮训练、每轮测试集评估，最后画出 5 张测试图片的特征图。输出文件：

- `outputs/feature_maps.png`：原图、conv1 与 conv2 特征图对照
- `outputs/training_curve.png`：测试损失与准确率曲线
- `outputs/train_log.txt`：每轮指标记录

## 方法与参数

`conv1`（1→6，5×5，padding=2）→ sigmoid → 2×2 平均池化 → `conv2`（6→16，5×5）→ sigmoid → 2×2 平均池化 → 展平成 400 维 → 全连接 120 → 84 → 10。

激活函数 sigmoid，损失为交叉熵，优化器 Adam，学习率 0.01，batch size 512，训练 30 轮，参数量约 6.2 万。卷积层用卷积核提取边缘、形状等局部特征，池化层缩小特征图，全连接层输出 10 个数字的得分。

## 结果

前 4 轮准确率约 11.35%，第 5 轮起快速上升，第 10 轮达到 97.75%。最好成绩 98.77%（第 28 轮），最后一轮 98.66%，测试损失 0.0480。

conv1 输出 6 张 28×28 特征图，conv2 输出 16 张 5×5 特征图。把各通道相加后可以看到，浅层保留数字轮廓，深层更概括。另做了一组小对照：学习率取 0.001 时第一轮为 32.69%，激活函数用 ReLU 时第一轮为 90.22%，收敛更平稳。

![测试损失与准确率曲线](assets/training_curve.png)

## 结论

浅层特征保留数字的笔画轮廓，深层把特征压缩得更概括；训练前几轮变化较慢，之后很快稳定，整体效果良好。
