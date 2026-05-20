import torch
from torch import nn
from torchvision import models
import torchvision.transforms as transforms
from math import floor
import numpy as np
    
class CNN(nn.Module):
    """
    A simple CNN model with configurable layers, kernel sizes, strides, and pooling sizes.
    """

    def __init__(
            self, in_channels, n_filters, kernel_sizes, strides, pooling_sizes): 
        """
        Initializes the CNN model.
        
        param in_channels: int, number of input channels
        param n_filters: list of int, number of filters for each convolutional layer
        param kernel_sizes: list of int, kernel sizes for each convolutional layer
        param strides: list of int, strides for each convolutional layer
        param pooling_sizes: list of int, pooling sizes for each pooling layer
        """
        super(CNN, self).__init__()

        layers = []
        n_c = in_channels
        for f, k, s, p in zip(n_filters, kernel_sizes, strides, pooling_sizes):
            if k > 0:
                layers.append(nn.Conv2d(n_c, f, kernel_size=k, stride=s))
                layers.append(nn.BatchNorm2d(f))
                layers.append(nn.ReLU())
                n_c = f
            if p > 1:
                layers.append(nn.MaxPool2d(kernel_size=p, stride=p))

        self.layers = nn.Sequential(*layers)
        self.out_channels = n_filters[-1]

    def forward(self, x):
        """
        Forward pass through the CNN model.

        param x: torch.Tensor, input tensor
        return: torch.Tensor, output tensor after passing through the CNN layers
        """
        for layer in self.layers:
            x = layer(x)
        return x

class SpatialBranch(nn.Module):
    """
    A branch of the model that processes spatial features using convolutional layers.
    It applies a series of convolutional layers followed by max pooling and a final cropping operation.
    """

    def __init__(self, in_channels, out_channels, kernel_sizes, strides, pooling_sizes, crop_output=True): 
        """
        Initializes the SpatialBranch model.

        param in_channels: int, number of input channels
        param out_channels: int, number of output channels
        param kernel_sizes: list of int, kernel sizes for each convolutional layer
        param strides: list of int, strides for each convolutional layer
        param pooling_sizes: list of int, pooling sizes for each pooling layer
        param crop_output: bool, whether to crop the output to a specific size
        """
        super(SpatialBranch, self).__init__()
        self.crop_output = crop_output

        conv_layers = []
        for i, (k, s, p) in enumerate(zip(kernel_sizes, strides, pooling_sizes)):
            if k > 0:
                if i == 0: 
                    conv_layers.append(nn.Conv2d(in_channels, out_channels, k, stride=s)) 
                else:
                    conv_layers.append(nn.Conv2d(out_channels, out_channels, k, stride=s)) 
                conv_layers.append(nn.BatchNorm2d(out_channels)) 
                conv_layers.append(nn.ReLU())#SiLU())#
            if p > 1:
                conv_layers.append(nn.MaxPool2d(kernel_size=p, stride=p))

        self.conv_layers = nn.Sequential(*conv_layers)
        self.crop = transforms.CenterCrop(1)
        
    def forward(self, x):
        """
        Forward pass through the SpatialBranch model.
        param x: torch.Tensor, input tensor
        return: torch.Tensor, output tensor after passing through the convolutional layers and cropping
        """
        x = self.conv_layers(x)
        if self.crop_output: x = self.crop(x).squeeze(2,3)
        return x
    
class MultiResolutionModel(nn.Module):
    """
    A multi-resolution model that combines a backbone CNN with multiple spatial branches.
    It processes input data through the backbone and then through each spatial branch, concatenating the results.
    """

    def __init__(self, in_channels, target_size, backbone_params, spatial_params):
        """
        Initializes the MultiResolutionModel.

        param in_channels: int, number of input channels
        param target_size: int or None, size of the output layer; if None, no linear layer is added
        param backbone_params: dict, parameters for the backbone CNN
        param spatial_params: dict, parameters for the spatial branches
        """
        super(MultiResolutionModel, self).__init__()
        if target_size is None:
            self.linear_layer = False
            self.out_size = spatial_params['out_channels']*len(spatial_params['kernel_sizes'])
        else:
            self.linear_layer = True
            self.out_size = target_size

        self.backbone = CNN(in_channels, backbone_params['n_filters'], backbone_params['kernel_sizes'], backbone_params['strides'], backbone_params['pooling_sizes']) 
        self.spatial_branches = nn.ModuleList([SpatialBranch(
            self.backbone.out_channels, spatial_params['out_channels'], k, d, p
        ) for k, d, p in zip(spatial_params['kernel_sizes'], spatial_params['strides'], spatial_params['pooling_sizes'])])
    
        if self.linear_layer:
            self.linear = nn.Linear(spatial_params['out_channels']*len(spatial_params['kernel_sizes']), target_size, bias=False)
        
    def forward(self, x):
        """
        Forward pass through the MultiResolutionModel.

        param x: torch.Tensor, input tensor
        return: torch.Tensor, output tensor after passing through the backbone and spatial branches; if linear layer is present, also returns the prediction
        """
        x = self.backbone(x)
        xlist = [branch(x) for branch in self.spatial_branches]
        x = torch.cat(xlist, dim=1)
        if self.linear_layer:
            pred = torch.squeeze(self.linear(x))
            return pred, x
        else:
            return x

class MultimodalModel(nn.Module):
    """
    A multimodal model that combines multiple MultiResolutionModel models for different modalities.
    It processes input data through each model and concatenates the results before passing them through a final linear layer.
    """

    def __init__(self, models, target_size):
        """
        Initializes the MultimodalModel.
        
        param models: list of nn.Module, each representing a different modality model
        param target_size: int, size of the output layer
        """
        super(MultimodalModel, self).__init__()
        self.models = models
        self.n_modalities = len(self.models)
        self.fc = nn.Linear(np.sum([m.out_size for m in models]), target_size)
        
    def forward(self, x_list):
        """
        Forward pass through the MultimodalModel.
        
        param x_list: list of torch.Tensor, each tensor corresponding to a different modality
        return: torch.Tensor, output tensor after passing through all models and the final linear layer; also returns the concatenated output from all models
        """
        x_out = []
        for x, model in zip(x_list, self.models):
            out = model(x)
            x_out.append(out)
        x_cat = torch.cat(x_out, dim=1)
        x = self.fc(x_cat)
        return x, x_cat
