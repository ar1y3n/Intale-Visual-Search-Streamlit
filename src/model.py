import torch
import torch.nn as nn
import torchvision.models as models

class EmbeddingNet(nn.Module):
    def __init__(self, embedding_dim=128, pretrained=True):
        super(EmbeddingNet, self).__init__()
        # Use ResNet18 as backbone
        self.backbone = models.resnet18(pretrained=pretrained)
        
        # Modify first layer to accept 1 channel (Grayscale) instead of 3 (RGB)
        # ResNet18 conv1: Conv2d(3, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Remove the last fully connected layer (fc)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity() # Replace with identity to get features
        
        # Add a new embedding head
        self.head = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Linear(512, embedding_dim)
        )

    def forward(self, x):
        features = self.backbone(x)
        embeddings = self.head(features)
        # L2 Normalize embeddings so they lie on a hypersphere
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings

class TripletNet(nn.Module):
    def __init__(self, embedding_net):
        super(TripletNet, self).__init__()
        self.embedding_net = embedding_net

    def forward(self, x1, x2, x3):
        output1 = self.embedding_net(x1)
        output2 = self.embedding_net(x2)
        output3 = self.embedding_net(x3)
        return output1, output2, output3

    def get_embedding(self, x):
        return self.embedding_net(x)
