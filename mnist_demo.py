import torch
from torchvision import datasets, transforms

print("PyTorch 版本:", torch.__version__)
print("CUDA 可用:", torch.cuda.is_available())

train_data = datasets.MNIST(
    root="data/mnist",
    train=True,
    transform=transforms.ToTensor(),
    download=True
)

test_data = datasets.MNIST(
    root="data/mnist",
    train=False,
    transform=transforms.ToTensor(),
    download=True
)

print("训练集数量:", len(train_data))
print("测试集数量:", len(test_data))