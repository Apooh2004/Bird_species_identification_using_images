import torch
from torchvision import transforms
from PIL import Image
import os

# load the model from .pth file
MODEL_PATH = os.path.join(os.path.dirname(__file__), "bird_species_resnet50.pth")

# this will hold the class labels; if the checkpoint contains
# them (common when saving a training run) we'll overwrite this list.
dog_classes = []  # filled in by load_model if possible


def load_model(device="cpu"):
    # load checkpoint and determine how it was saved
    from torchvision import models

    checkpoint = torch.load(MODEL_PATH, map_location=device)

    # if we saved class names in the checkpoint, use them
    if isinstance(checkpoint, dict) and "class_names" in checkpoint:
        global dog_classes
        dog_classes = list(checkpoint["class_names"])

    # locate the state dict under common keys
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and any(k.startswith("conv1") for k in checkpoint.keys()):
        # assume this dict *is* a state_dict
        state = checkpoint
    else:
        # not a state dict, assume entire model was saved
        checkpoint.eval()
        return checkpoint.to(device)

    # build the network architecture and load weights
    model = models.resnet50(pretrained=False)
    num_classes = len(dog_classes) if dog_classes else model.fc.out_features
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, num_classes)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model


def clean_label(label: str) -> str:
    """Return a more user-friendly version of the model label.

    Many of the training subfolders are prefixed with an index and use
    underscores, e.g. ``200.common_Yellowthroat``.  Strip any leading digits,
    dots or underscores and then replace remaining underscores with spaces.
    """
    import re

    # strip leading digits, dots, and underscores
    cleaned = re.sub(r'^[\d\._]+', '', label)
    # replace underscores with spaces
    cleaned = cleaned.replace('_', ' ')
    return cleaned


def predict(image_path, model=None, device="cpu"):
    if model is None:
        model = load_model(device)

    img = Image.open(image_path).convert("RGB")
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
    probs = torch.softmax(output, dim=1)
    top_prob, top_idx = probs.topk(1)
    label = dog_classes[top_idx.item()]
    # clean up label by stripping any numeric prefix and converting underscores
    label = clean_label(label)
    return label, top_prob.item()


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
    image_path = sys.argv[1]
    label, prob = predict(image_path)
    print(f"Prediction: {label} ({prob:.4f})")
