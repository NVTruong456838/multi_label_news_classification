import torch

checkpoint = torch.load(
    "checkpoints/bigru/bigru_best.pt",
    map_location="cpu"
)

print(type(checkpoint))

print("\nKEYS:\n")

for key in checkpoint.keys():

    print(key)