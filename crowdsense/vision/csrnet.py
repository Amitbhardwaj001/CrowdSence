"""CSRNet (Li, Zhang and Chen, CVPR 2018): crowd counting with a density map.

Front end: the first 10 convolution layers of VGG-16. Back end: dilated convolutions that keep the
resolution while widening the view. The output is a density map whose sum is the number of people.

Weights are not bundled. Train on a public crowd-counting dataset (for example ShanghaiTech Part B,
which is street scenes from fixed cameras) and save the state dict to ``models/csrnet.pth``.
"""
import torch
from torch import nn


def _layers(cfg, in_ch, dilation=1):
    layers = []
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(2, 2))
        else:
            layers += [nn.Conv2d(in_ch, v, 3, padding=dilation, dilation=dilation), nn.ReLU(inplace=True)]
            in_ch = v
    return nn.Sequential(*layers)


class CSRNet(nn.Module):
    FRONT = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512]
    BACK = [512, 512, 512, 256, 128, 64]

    def __init__(self):
        super().__init__()
        self.frontend = _layers(self.FRONT, 3)
        self.backend = _layers(self.BACK, 512, dilation=2)
        self.output = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        return self.output(self.backend(self.frontend(x)))

    @classmethod
    def with_vgg_frontend(cls):
        """Start from ImageNet VGG-16 weights (needs torchvision and a one-time download)."""
        from torchvision.models import vgg16, VGG16_Weights
        model = cls()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        convs_src = [m for m in vgg if isinstance(m, nn.Conv2d)][:10]
        convs_dst = [m for m in model.frontend if isinstance(m, nn.Conv2d)]
        for s, d in zip(convs_src, convs_dst):
            d.weight.data.copy_(s.weight.data)
            d.bias.data.copy_(s.bias.data)
        return model
