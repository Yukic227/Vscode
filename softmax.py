import torch
from IPython import display
from d2l import torch as d2l
# 生成数据集
batch_size = 256#每个批次的样本数
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size)#训练和测试数据迭代器

num_inputs = 784#输入个数 长度为28*28的图像展平后得到的输入个数
num_outputs = 10#输出个数 标签的类别数为10

W = torch.normal(0, 0.01, size=(num_inputs, num_outputs), requires_grad=True)
b = torch.zeros(num_outputs, requires_grad=True)

X = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])#定义一个矩阵X
X.sum(0, keepdim=True), X.sum(1, keepdim=True)

def softmax(X):#定义softmax函数
    X_exp = torch.exp(X)
    partition = X_exp.sum(1, keepdim=True)
    return X_exp / partition

X = torch.normal(0, 1, (2, 5))
X_prob = softmax(X)#计算softmax函数的输出
X_prob, X_prob.sum(1)#softmax函数的输出是一个二维张量，其中每行表示一个样本的预测概率分布。每行的元素之和为1。

def net(X):
    return softmax(torch.matmul(X.reshape((-1, W.shape[0])), W) + b)#定义模型net，
                                #输入X经过展平后与权重矩阵W相乘，再加上偏置b，最后通过softmax函数得到预测概率分布。

y = torch.tensor([0, 2])#定义一个标签张量y，表示两个样本的真实类别标签。第一个样本的标签为0，第二个样本的标签为2。
y_hat = torch.tensor([[0.1, 0.3, 0.6], [0.3, 0.2, 0.5]])
y_hat[[0, 1], y]#使用高级索引从y_hat中选择对应于标签y的预测概率。
   #对于第一个样本，选择第0列的值0.1；对于第二个样本，选择第2列的值0.5。因此，输出为一个包含两个元素的张量，分别是0.1和0.5。

def cross_entropy(y_hat, y):#定义交叉熵损失函数，计算预测概率分布y_hat与真实标签y之间的损失。
    return -torch.log(y_hat[range(len(y_hat)), y])#用高级索引选择预测概率，并取对数后取负号，得到交叉熵损失值。

cross_entropy(y_hat, y)

def accuracy(y_hat, y):  
    """计算预测正确的数量。"""
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        y_hat = y_hat.argmax(axis=1)#用argmax函数找到预测概率分布中最大值的索引，得到预测类别标签。
    cmp = y_hat.type(y.dtype) == y#将预测类别标签和真实标签进行比较，得到一个布尔张量cmp，其中每个元素表示预测是否正确。
    return float(cmp.type(y.dtype).sum())

accuracy(y_hat, y) / len(y)

def evaluate_accuracy(net, data_iter):  
    """计算在指定数据集上模型的精度。"""
    if isinstance(net, torch.nn.Module):#如果net是一个torch.nn.Module对象，则将其设置为评估模式。
        net.eval()
    metric = Accumulator(2)#创建一个Accumulator对象，用于累加正确预测的数量和总样本数量。
    for X, y in data_iter:
        metric.add(accuracy(net(X), y), y.numel())
    return metric[0] / metric[1]#计算并返回模型在数据集上的精度，即正确预测的数量除以总样本数量。

class Accumulator:  
    """在`n`个变量上累加。"""
    def __init__(self, n):
        self.data = [0.0] * n

    def add(self, *args):
        self.data = [a + float(b) for a, b in zip(self.data, args)]#将传入的参数args与当前的累加值self.data
                                                                    #进行逐元素相加，并更新self.data的值。
    def reset(self):
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

evaluate_accuracy(net, test_iter)

def train_epoch_ch3(net, train_iter, loss, updater):  
    """训练模型一个迭代周期。"""
    if isinstance(net, torch.nn.Module):
        net.train()
    metric = Accumulator(3)
    for X, y in train_iter:
        y_hat = net(X)#计算模型的预测值y_hat
        l = loss(y_hat, y)#计算预测值y_hat与真实标签y之间的损失l
        if isinstance(updater, torch.optim.Optimizer):
            updater.zero_grad()#清零优化器的梯度
            l.backward()#反向传播计算梯度
            updater.step()#更新模型参数
            metric.add(
                float(l) * len(y), accuracy(y_hat, y),#将损失值l乘以当前批次的样本数量len(y)，
                                #并将其与正确预测的数量accuracy(y_hat, y)和总样本数量y.numel()一起累加到metric中。
                y.size().numel())#将当前批次的样本数量y.size().numel()累加到metric中，用于计算平均损失和精度。
        else:
            l.sum().backward()
            updater(X.shape[0])
            metric.add(float(l.sum()), accuracy(y_hat, y), y.numel())
    return metric[0] / metric[2], metric[1] / metric[2]#计算并返回平均损失和精度，
                                                #即总损失除以总样本数量和正确预测的数量除以总样本数量。