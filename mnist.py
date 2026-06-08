import torch
from torchvision import datasets, transforms
import torch.nn as nn
import torch.optim as optim

#data
train_data = datasets.MNIST(root="data/mnist", train=True, 
                                              transform=transforms.ToTensor(), download=True)
test_data = datasets.MNIST(root="data/mnist", train=False, 
                                              transform=transforms.ToTensor(), download=True)

batch_size = 100
train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)

#net
# 定义MLP网络 继承nn.Module
class MLP(nn.Module):
    #input_size: 输入层大小，hidden_size: 隐藏层大小，num_classes: 输出分类的数量
    def __init__(self, input_size, hidden_size, num_classes):
        super(MLP, self).__init__()
        #第一个全连接层，输入大小为input_size，输出大小为hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        #ReLU激活函数
        self.relu = nn.ReLU()
        #第二个全连接层，输入大小为hidden_size，输出大小为hidden_size
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        #第三个全连接层，输入大小为hidden_size，输出大小为num_classes
        self.fc3 = nn.Linear(hidden_size, num_classes)

    #定义forward函数 x是输入数据
    def forward(self, x):
        #第一层运算
        out = self.fc1(x)
        #将上一步的几个送到激活函数
        out = self.relu(out)
        #将上一步的结果送到fc2
        out = self.fc2(out)
        #将上一步的结果送到激活函数
        out = self.relu(out)
        #将上一步的结果送到fc3得到最终输出
        out = self.fc3(out)
        return out

# 定义模型参数   
input_size = 28 * 28
hidden_size = 512  
num_classes = 10

#初始化
model = MLP(input_size, hidden_size, num_classes)

#loss
criterion = nn.CrossEntropyLoss()  # 定义损失函数

#optim
learning_rate = 0.001# 定义学习率
optimizer = optim.Adam(model.parameters(), lr=learning_rate)  # 定义优化器

#train
num_epochs = 10# 定义训练的轮数
for epoch in range(num_epochs):
    for i, (images, labels) in enumerate(train_loader):
        # 将输入图像展平为一维向量
        images = images.view(-1, 28 * 28)
        # 前向传播 将数据送到网络中
        outputs = model(images)
        #计算损失
        loss = criterion(outputs, labels)

        # 将梯度清零，反向传播，更新权重
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (i+1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')

#test
# 测试网络
with torch.no_grad():
    correct = 0
    total = 0
    #从test_loader中循环获取图像和标签
    for images, labels in test_loader:
        images = images.view(-1, 28 * 28)
        outputs = model(images)
        #取出输出中概率最大的类别作为预测结果
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    print(f'Accuracy of the network on the 10000 test images: {100 * correct / total:.2f}%')

#save
torch.save(model.state_dict(), 'mnist_mlp.pkl')