import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
import numpy as np
import os

class ResnetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResnetBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResnetEncoder(nn.Module):
    def __init__(self, num_layers=18):
        super(ResnetEncoder, self).__init__()
        
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # ResNet layers
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        
        # Define channel dimensions for decoder
        self.num_ch_enc = [64, 64, 128, 256, 512]
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, planes, blocks, stride=1):
        layers = []
        layers.append(ResnetBlock(self.inplanes, planes, stride))
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(ResnetBlock(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        
        return [x1, x2, x3, x4]

class DepthDecoder(nn.Module):
    def __init__(self, num_ch_enc, scales=range(4), num_output_channels=1, use_skips=True):
        super(DepthDecoder, self).__init__()
        
        self.num_output_channels = num_output_channels
        self.use_skips = use_skips
        self.scales = scales
        
        # Simplified decoder architecture
        self.upconv4 = nn.ConvTranspose2d(512, 256, 3, stride=2, padding=1, output_padding=1)
        self.upconv3 = nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1)
        self.upconv2 = nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1)
        self.upconv1 = nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1)
        
        self.dispconv4 = nn.Conv2d(256, num_output_channels, 3, 1, 1)
        self.dispconv3 = nn.Conv2d(128, num_output_channels, 3, 1, 1)
        self.dispconv2 = nn.Conv2d(64, num_output_channels, 3, 1, 1)
        self.dispconv1 = nn.Conv2d(32, num_output_channels, 3, 1, 1)
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_features):
        self.outputs = {}
        
        # Simple decoder forward pass
        x = input_features[-1]  # Start with the deepest feature
        
        # Scale 4
        x4 = self.upconv4(x)
        self.outputs[("disp", 4)] = self.sigmoid(self.dispconv4(x4))
        
        # Scale 3
        x3 = self.upconv3(x4)
        self.outputs[("disp", 3)] = self.sigmoid(self.dispconv3(x3))
        
        # Scale 2
        x2 = self.upconv2(x3)
        self.outputs[("disp", 2)] = self.sigmoid(self.dispconv2(x2))
        
        # Scale 1
        x1 = self.upconv1(x2)
        self.outputs[("disp", 1)] = self.sigmoid(self.dispconv1(x1))
        
        return self.outputs

class MonoDepth2(nn.Module):
    def __init__(self, num_layers=18, scales=range(4), num_output_channels=1, use_skips=True):
        super(MonoDepth2, self).__init__()
        
        self.encoder = ResnetEncoder(num_layers)
        self.decoder = DepthDecoder(
            self.encoder.num_ch_enc, scales, num_output_channels, use_skips
        )
        
    def forward(self, x):
        features = self.encoder(x)
        outputs = self.decoder(features)
        return outputs

def load_monodepth2_model(model_path):
    """Load MonoDepth2 model from checkpoint"""
    model = MonoDepth2()
    
    if torch.cuda.is_available():
        model = model.cuda()
    
    # Load encoder weights
    if os.path.exists(os.path.join(model_path, 'encoder.pth')):
        encoder_state_dict = torch.load(os.path.join(model_path, 'encoder.pth'), 
                                      map_location=torch.device('cpu'))
        
        # Handle the encoder state dict structure
        if 'encoder.' in list(encoder_state_dict.keys())[0]:
            # Remove 'encoder.' prefix from keys
            encoder_state_dict = {k.replace('encoder.', ''): v for k, v in encoder_state_dict.items()}
        
        try:
            model.encoder.load_state_dict(encoder_state_dict, strict=False)
            print("Loaded encoder weights")
        except Exception as e:
            print(f"Warning: Could not load encoder weights strictly: {e}")
            # Try loading with partial matching
            model.encoder.load_state_dict(encoder_state_dict, strict=False)
    
    # Load depth decoder weights
    if os.path.exists(os.path.join(model_path, 'depth.pth')):
        depth_state_dict = torch.load(os.path.join(model_path, 'depth.pth'), 
                                    map_location=torch.device('cpu'))
        
        # Handle the decoder state dict structure
        if 'decoder.' in list(depth_state_dict.keys())[0]:
            # Remove 'decoder.' prefix from keys
            depth_state_dict = {k.replace('decoder.', ''): v for k, v in depth_state_dict.items()}
        
        try:
            model.decoder.load_state_dict(depth_state_dict, strict=False)
            print("Loaded depth decoder weights")
        except Exception as e:
            print(f"Warning: Could not load decoder weights strictly: {e}")
            # Try loading with partial matching
            model.decoder.load_state_dict(depth_state_dict, strict=False)
    
    model.eval()
    return model
