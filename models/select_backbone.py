import torch.nn as nn
from torchvision.models import resnet18, resnet50, resnet101

def select_backbone(network='resnet50', first_channel=3):
    if network == "resnet50":
        model = resnet50(pretrained=True)
        feature_size = 2048
        # Replace the final fully connected layer with an Identity layer to extract features
        model.fc = nn.Identity()
    elif network == "resnet101":
        model = resnet101(pretrained=True)
        feature_size = 2048  # ResNet-101 also outputs 2048-dim features
        # Replace the final fully connected layer with an Identity layer to extract features
        model.fc = nn.Identity()
    elif network == "resnet18":
        model = resnet18(pretrained=True)
        feature_size = 512
        # Replace the final fully connected layer with an Identity layer to extract features
        model.fc = nn.Identity()
    else:
        raise NotImplementedError(f"Backbone '{network}' is not implemented. "
                                  f"Choose from: resnet18, resnet50, resnet101")
    
    return model, feature_size
