import torch
import torch.nn as nn
import torchvision.models as models

class Custom2DCNN(nn.Module):
    def __init__(self, num_classes=5):
        super(Custom2DCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2), 

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2), 

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)) 
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x



def get_resnet18(num_classes=5):
    # Загружаем предобученные веса ImageNet
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    

    model.conv1 = nn.Conv2d(
        in_channels=1, 
        out_channels=64, 
        kernel_size=7, 
        stride=2, 
        padding=3, 
        bias=False
    )
    
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model



def get_mobilenet_v3(num_classes=5):
    # Загружаем веса
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    

    first_conv = model.features[0][0]
    model.features[0][0] = nn.Conv2d(
        in_channels=1, 
        out_channels=first_conv.out_channels, 
        kernel_size=first_conv.kernel_size, 
        stride=first_conv.stride, 
        padding=first_conv.padding, 
        bias=False
    )
    

    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def model_factory(model_name: str, num_classes: int = 5):
    if model_name == "custom_cnn":
        return Custom2DCNN(num_classes)
    elif model_name == "resnet18":
        return get_resnet18(num_classes)
    elif model_name == "mobilenet_v3":
        return get_mobilenet_v3(num_classes)
    else:
        raise ValueError(f"Неизвестная модель: {model_name}")