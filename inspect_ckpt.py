import torch

MODEL_PATH = r"d:\Bird_species_images\bird_species_resnet50.pth"
ck = torch.load(MODEL_PATH, map_location='cpu')
print("type:", type(ck))
if isinstance(ck, dict):
    print("keys:")
    for k in ck.keys():
        print("  ", k)
