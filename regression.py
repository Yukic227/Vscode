import numpy as np
import torch
# 设置随机种子以确保结果可重复 每次运行代码生成的数据都相同
np.random.seed(42)

# 生成随机数据
x = np.random.rand(100, 1)  # 100个样本，1个特征
y = 1 + 2 * x + 0.1 * np.random.randn(100, 1)   # 线性关系加上噪声

# 转换为PyTorch张量
x_tensor = torch.from_numpy(x).float()
y_tensor = torch.from_numpy(y).float()

#设置超参数
learning_rate = 0.1# 定义学习率α
num_epochs = 1000# 定义训练的轮数 迭代次数

# 初始化权重和偏置
w = torch.randn(1, requires_grad=True)  # 权重初始化为随机值
b = torch.zeros(1, requires_grad=True)  # 偏置初始化为0

# 训练模型
for epoch in range(num_epochs):
    # 前向传播 计算预测值
    y_pred = w * x_tensor + b

    # 计算损失 均方误差损失函数
    loss = ((y_pred - y_tensor) ** 2).mean()

    # 反向传播 计算梯度
    loss.backward()

    # 更新权重和偏置 使用梯度下降法更新参数
    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad

        # 清零梯度 为下一次迭代做准备
        w.grad.zero_()
        b.grad.zero_()

# 输出训练结果
print('w:', w)
print('b:', b)
print("loss:", loss.item())
