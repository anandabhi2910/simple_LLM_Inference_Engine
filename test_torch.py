import torch
torch.set_num_threads(1)

a = torch.randn(2, 3)
b = torch.randn(3, 4)
c = a @ b
print("matmul ok:", c.shape)

import torch.nn.functional as F
q = torch.randn(1, 4, 10, 8)
k = torch.randn(1, 4, 10, 8)
v = torch.randn(1, 4, 10, 8)
out = F.scaled_dot_product_attention(q, k, v)
print("sdpa ok:", out.shape)