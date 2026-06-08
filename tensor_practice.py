import torch
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print("=" * 50)
print("练习1：torch.mm —— 二维矩阵乘法")
print("=" * 50)

# 创建两个矩阵
A = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])          # 形状 (2, 3)

B = torch.tensor([[7, 8],
                  [9, 10],
                  [11, 12]])           # 形状 (3, 2)

print(f"A 形状: {A.shape}")            # torch.Size([2, 3])
print(f"B 形状: {B.shape}")            # torch.Size([3, 2])

# 矩阵乘法：2×3 乘 3×2 → 2×2
C = torch.mm(A, B)
print(f"C = A × B 形状: {C.shape}")    # torch.Size([2, 2])
print(f"C 的值:\n{C}")
# 输出：
# tensor([[ 58,  64],
#         [139, 154]])

# 手算验证第1个元素：1×7 + 2×9 + 3×11 = 7+18+33 = 58 ✓
# 手算验证第2个元素：1×8 + 2×10 + 3×12 = 8+20+36 = 64 ✓