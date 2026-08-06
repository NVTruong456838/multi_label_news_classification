import torch

ckpt = torch.load(
    "checkpoints/phobert/phobert_best.pt",
    map_location="cpu"
)

print(type(ckpt))

if isinstance(ckpt, dict):
    print("\nKEYS:")
    for k in ckpt.keys():
        print(k)