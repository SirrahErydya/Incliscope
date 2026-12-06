from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import transforms
import torch.nn.functional as F
import numpy as np
import os
import tqdm
import pickle
from PIL import Image


class InclinationDataset(Dataset):
    """
    Base data set for galaxy images with declinations and uncertainty
    """
    def __init__(self, data_path, file_ending, img_size=128, limit=np.inf):
        self.data_path = data_path
        self.data = {}
        self.identifiers = []
        self.img_size = img_size
        counter = 0

        # Load or create the data info file
        if file_ending == 'pkl':
            self.data_info = {}
        elif file_ending == 'jpg' or file_ending == 'png':
            with open(data_path / Path('data_info.pkl'), 'rb') as im:
                self.data_info = pickle.load(im)
        else:
            raise ValueError('Unknown file ending: {0}. Must be pkl or jpg.'.format(file_ending))

        # Load and prepare the data points
        for file_name in tqdm.tqdm(os.listdir(data_path)):
            if file_name.endswith(file_ending):
                name = file_name.split('.')[0]
                if file_ending == 'pkl':
                    # Point Cloud Data
                    with open(os.path.join(data_path, file_name), 'rb') as pfile:
                        datapoint = pickle.load(pfile)
                elif file_ending == 'jpg' or file_ending == 'png':
                    # Image Data
                    img_path = data_path / Path(file_name)
                    datapoint = Image.open(img_path)
                else:
                    raise ValueError('Unknown file ending: {0}. Must be pkl, jpg, or png.'.format(file_ending))
                if self.prepare_data(datapoint, name):
                    counter += 1
            if counter > limit:
                break
        self.length = len(self.identifiers)

    def __getitem__(self, idx):
        id_str = self.identifiers[idx]
        img = self.data[id_str]
        inc = self.data_info[id_str]['inclination']

        if inc < -90:
            inc += 180
        if inc > 90:
            inc -= 180
        std = self.data_info[id_str]['stddev']
        return id_str, img, np.abs(inc), std

    def __len__(self):
        return self.length

    def prepare_data(self, data_point, id_str):
        if data_point.size[0] != self.img_size or data_point.size[1] != self.img_size:
            data_point = data_point.resize((self.img_size, self.img_size))

        tensor_image = transforms.ToTensor()(data_point)
        self.identifiers.append(id_str)
        self.data[id_str] = tensor_image
        return True
