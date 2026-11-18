import os
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.select_backbone import select_backbone

class AdaptationModel(nn.Module): 
    """
    Adaptation Model to adapt to the target domain
    """
    def __init__(self, args, device, network = 'resnet50'):
        super(AdaptationModel, self).__init__()

        self.rgb_backbone, feature_size = select_backbone(network, first_channel = 3)
        self.dropout = nn.Dropout(p=args.dropout)
        self.classifier = nn.Linear(feature_size, args.num_classes)
        
    def forward(self, image, args):
        
        rgb_feat = self.rgb_backbone(image)
        dropped_feat = self.dropout(rgb_feat)
        rgb_logits = self.classifier(dropped_feat)

        return [rgb_logits], [rgb_feat]



class SourceOnlyModel(nn.Module):
    
    """
    The source-only model based on ResNet
    """

    def __init__(self, args, network = 'resnet50'):
        super(SourceOnlyModel, self).__init__()

        self.rgb_backbone, feature_size = select_backbone(network, first_channel = 3)
        self.classifier = nn.Linear(feature_size, args.num_classes)

    def forward(self, image, args):

        rgb_feat = self.rgb_backbone(image)
        rgb_logits = self.classifier(rgb_feat)

        return [rgb_logits], [rgb_feat]
