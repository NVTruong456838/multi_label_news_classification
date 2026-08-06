import torch

checkpoint = torch.load(
    "checkpoints/bilstm/bilstm_best.pt",
    map_location="cpu"
)

print(type(checkpoint))

print("\nKEYS:\n")

for key in checkpoint.keys():

    print(key)