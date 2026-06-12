#%matplotlib inline
import torch
import torchvision#计算机视觉模型库
import matplotlib.pyplot as plt#用于绘图、显示图像
from torch.utils import data#用于构造DataLoader 方便读取数据
from torchvision import transforms#数据操作库
from d2l import torch as d2l#使用svg格式显示图像

d2l.use_svg_display()#使用svg格式显示图像，清晰度高一些

trans = transforms.ToTensor()#将图片转换成pytorch的张量格式
mnist_train = torchvision.datasets.FashionMNIST(
    root="../data", train=True, transform=trans, download=True)#下载训练数据集并将图像转化为张量
#数据集保存到当前代码文件上一级目录的 data 文件夹中  读取图片时自动执行 ToTensor() 转换
mnist_test = torchvision.datasets.FashionMNIST(
    root="../data", train=False, transform=trans, download=True)
print(len(mnist_train), len(mnist_test))#训练数据集和测试数据集的样本数
print(mnist_train[0][0].shape)#每个图像是28*28的灰度图像，通道数为1 
#mnist_train[0][0] 表示第一张图片 mnist_train[0][1] 表示第一张图片的标签

def get_fashion_mnist_labels(labels):  
    """返回Fashion-MNIST数据集的文本标签。"""
    text_labels = [
        't-shirt', 'trouser', 'pullover', 'dress', 'coat', 'sandal', 'shirt',
        'sneaker', 'bag', 'ankle boot']
    return [text_labels[int(i)] for i in labels]#将数字标签转化为文本标签

def show_images(imgs, num_rows, num_cols, titles=None, scale=1.5):  
    """Plot a list of images."""
    figsize = (num_cols * scale, num_rows * scale)#图像的大小
    _, axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize)
    axes = axes.flatten()
    for i, (ax, img) in enumerate(zip(axes, imgs)):
        if torch.is_tensor(img):#若当前图像为张量，则转化为numpy数组
            ax.imshow(img.numpy())
        else:
            ax.imshow(img)
        ax.axes.get_xaxis().set_visible(False)
        ax.axes.get_yaxis().set_visible(False)
        if titles:
            ax.set_title(titles[i])
    return axes

X, y = next(iter(data.DataLoader(mnist_train, batch_size=18)))#从训练数据集中读取一个批次的图像和标签 
                                                              #X是图片数据 y是标签数据
show_images(X.reshape(18, 28, 28), 2, 9, titles=get_fashion_mnist_labels(y))#显示图像
#X.shape通常是torch.Size([18, 1, 28, 28]) 也就是[批量大小, 通道数, 高度, 宽度] 显示灰度图时，不需要保留通道维度
plt.show()#显示图像

batch_size = 256#训练时，每次从数据集中读取 256 张图片
def get_dataloader_workers():
    """使用4个进程来读取数据。"""
    return 0#num_workers=0 更稳定

train_iter = data.DataLoader(mnist_train, batch_size, shuffle=True,
                              num_workers=get_dataloader_workers())#shuffle=True 打乱数据集的顺序，增加训练的随机性

timer = d2l.Timer()#测试完整遍历一次训练集需要的时间
for X, y in train_iter:
    continue
print(f'{timer.stop():.2f} sec')

#把下载数据、转换图片、创建 DataLoader 这些步骤封装起来，之后可以直接调用
def load_data_fashion_mnist(batch_size, resize=None):  
    """下载Fashion-MNIST数据集，然后将其加载到内存中。"""
    trans = [transforms.ToTensor()]
    if resize:
        trans.insert(0, transforms.Resize(resize))#先调整图像尺寸 再转化为张量
    trans = transforms.Compose(trans)#把多个图像处理步骤组合起来
    mnist_train = torchvision.datasets.FashionMNIST(root="../data",
                                                    train=True,
                                                    transform=trans,
                                                    download=True)
    mnist_test = torchvision.datasets.FashionMNIST(root="../data",
                                                   train=False,
                                                   transform=trans,
                                                   download=True)
    return (data.DataLoader(mnist_train, batch_size, shuffle=True,
                            num_workers=get_dataloader_workers()),
            data.DataLoader(mnist_test, batch_size, shuffle=False,
                            num_workers=get_dataloader_workers()))

train_iter, test_iter = load_data_fashion_mnist(32, resize=64)#每批读取 32 张图片。把图片大小调整为 64×64
for X, y in train_iter:
    print(X.shape, X.dtype, y.shape, y.dtype)
    break
#torch.Size([32, 1, 64, 64]) 32 张图片，每张图片 1 个通道，大小 64×64
#torch.float32 torch.Size([32]) 图片像素是浮点数
#torch.int64 标签是整数类型

#图片数据 X 的形状通常是： [batch_size, channels, height, width]
#标签 y 的形状通常是：[batch_size]
#例如：
#X.shape = torch.Size([32, 1, 64, 64])
#y.shape = torch.Size([32])
#即一批有 32 张图片，每张是 1 通道、64×64 的灰度图，对应 32 个类别标签。