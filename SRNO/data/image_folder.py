import os
import json
from PIL import Image

import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms


class ImageFolder(Dataset):

    def __init__(self, root_path, split_file=None, split_key=None, first_k=None,
                 repeat=1,preload=False):
        self.repeat = repeat

        if split_file is None:
            self.image_paths = sorted([os.path.join(root_path, fname) for fname in os.listdir(root_path)])
        else:
            with open(split_file, 'r') as f:
                self.image_paths = [os.path.join(root_path, fname) for fname in json.load(f)[split_key]]
        if first_k is not None:
            self.image_paths = self.image_paths[:first_k]
        if preload:
            self.preload_images()
        else:
            self.preloaded_images = [None]*len(self.image_paths)

    def __len__(self):
        return len(self.image_paths) * self.repeat

    def preload_images(self):
        """
        Preload all images into memory if RAM is sufficient.
        This method loads all images into a list during initialization.
        """
        self.preloaded_images = [transforms.ToTensor()(Image.open(img_path).convert("RGB")) for img_path in self.image_paths]
        print("All images preloaded into memory.")

    def __getitem__(self, idx):
        """
        Fetch an image either from preloaded memory or dynamically load it.
        """
        if self.preloaded_images[idx % len(self.preloaded_images)] is not None:
            # Fetch from preloaded images
            return self.preloaded_images[idx % len(self.preloaded_images)]
        else:
            # Dynamically load image
            img_path = self.image_paths[idx % len(self.image_paths)]
            image = Image.open(img_path).convert("RGB")
            return transforms.ToTensor()(image)


