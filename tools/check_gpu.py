"""Print torch / CUDA info and run a tiny matmul on the GPU."""

import torch

print("torch", torch.__version__, "| cuda build", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  gpu{i}: {p.name}, {p.total_memory / 2**30:.1f} GiB, cc {p.major}.{p.minor}")
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    print("matmul ok:", float((a @ a).float().mean()))
    print("bf16 supported:", torch.cuda.is_bf16_supported())
