from torchvision import models
import torch.nn as Neu
def make_resnet():
    resnet_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    resnet_model.fc = Neu.Linear(512,1)
    return resnet_model


