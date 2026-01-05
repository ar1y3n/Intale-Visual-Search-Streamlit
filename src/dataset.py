import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms
import numpy as np
from PIL import Image

class TripletFashionMNIST(Dataset):
    """
    Train: For each sample (anchor) randomly chooses a positive and negative samples
    """
    def __init__(self, root, train=True, transform=None, download=True):
        self.dataset = datasets.FashionMNIST(root=root, train=train, download=download, transform=None)
        self.transform = transform
        self.train = train
        self.labels = self.dataset.targets
        self.data = self.dataset.data
        self.labels_set = set(self.labels.numpy())
        self.label_to_indices = {label: np.where(self.labels.numpy() == label)[0]
                                 for label in self.labels_set}

    def __getitem__(self, index):
        img1, label1 = self.data[index], self.labels[index].item()
        
        # Positive sample (same label)
        positive_index = index
        while positive_index == index:
            positive_index = np.random.choice(self.label_to_indices[label1])
        
        # Negative sample (different label)
        negative_label = np.random.choice(list(self.labels_set - {label1}))
        negative_index = np.random.choice(self.label_to_indices[negative_label])
        
        img2 = self.data[positive_index]
        img3 = self.data[negative_index]
        
        # Convert to PIL for transforms
        img1 = Image.fromarray(img1.numpy(), mode='L')
        img2 = Image.fromarray(img2.numpy(), mode='L')
        img3 = Image.fromarray(img3.numpy(), mode='L')

        if self.transform is not None:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
            img3 = self.transform(img3)
        
        return (img1, img2, img3), [] # Return dummy label as we don't need it for triplet loss

    def __len__(self):
        return len(self.dataset)

def get_transforms():
    return transforms.Compose([
        transforms.Resize((28, 28)), # Keep original size or resize
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)) # Normalize for grayscale
    ])
