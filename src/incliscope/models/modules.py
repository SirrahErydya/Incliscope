"""
Native PyTorch modules defining different model architectures
"""
from torch import nn
import torch



class StrideCNN(nn.Module):
    """
    A simple convolutional neural network with a fixed input and output size.
    Used to compress the images before predicting a distribution.
    """
    def __init__(self, input_size, num_channels):
        super(StrideCNN, self).__init__()
        self.input_size = input_size
        self.convolution = nn.Sequential(
            # Input size: Img with shape num_channels x input_size x input_size
            # E.g: 1 x 128 x 128
            nn.Conv2d(in_channels=num_channels, out_channels=num_channels*2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_channels*2),
            nn.Tanh(),
            #nn.Dropout(0.2),
            # state size: num_channels*2 x input_size/2 x input_size/2
            # E.g: 2 x 64 x 64
            nn.Conv2d(in_channels=num_channels*2, out_channels=num_channels*4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_channels*4),
            nn.Tanh(),
            #nn.Dropout(0.2),
            # state size: num_channels*4 x input_size/4 x input_size/4
            # E.g. 4, 32, 32
            nn.Conv2d(in_channels=num_channels*4, out_channels=num_channels*8, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_channels*8),
            nn.Tanh(),
            #nn.Dropout(0.2),
            # state size: num_channels*8 x input_size/8 x input_size/8
            # E.g: 8, 16, 16
            nn.Conv2d(in_channels=num_channels*8, out_channels=num_channels*16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_channels*16),
            nn.Tanh(),
            #nn.Dropout(0.2),
            # state size: num_channels*16 x input_size/16 x input_size/16
            # E.g: 16, 8, 8
            nn.Conv2d(in_channels=num_channels*16, out_channels=num_channels*32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_channels*32),
            nn.Tanh(),
            #nn.Dropout(0.2),
            # state size: num_channels*32 x input_size/32 x input_size/32
            # E.g. 32, 4, 4
        )
        num_conv_layers = 5
        self.output_size = int(num_channels*(2**num_conv_layers) * (input_size/(2**num_conv_layers)) * (input_size/(2**num_conv_layers)))

    def forward(self, x):
        return self.convolution(x)

class PoolingCNN(nn.Module):
    def __init__(self, input_size, num_channels, out_channels=256):
        super(PoolingCNN, self).__init__()
        self.input_size = input_size
        #if out_channels < 32 or out_channels % 2 != 0:
            #raise ValueError("The number of output channels has to be a power of 2 (at least 32)")
        self.out_channels = out_channels
        self.convolution = nn.Sequential(
            # Input size: Img with shape num_channels x input_size x input_size
            # E.g: 3 x 128 x 128
            nn.Conv2d(in_channels=num_channels, out_channels=int(out_channels/4), kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(int(out_channels/4)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            #nn.Dropout(0.2),
            # state size: num_channels*2 x input_size/2 x input_size/2
            # E.g: 32 x 64 x 64
            nn.Conv2d(in_channels=int(out_channels/4), out_channels=int(out_channels/2), kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(int(out_channels/2)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            #nn.Dropout(0.2),
            # state size: num_channels*4 x input_size/4 x input_size/4
            # E.g. 64, 32, 32
            nn.Conv2d(in_channels=int(out_channels/2), out_channels=int(out_channels), kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(int(out_channels)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            #nn.Dropout(0.2),
            # state size: num_channels*8 x input_size/8 x input_size/8
            # E.g: 8, 16, 16
            nn.Conv2d(in_channels=int(out_channels), out_channels=int(out_channels), kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(int(out_channels)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            #nn.Dropout(0.2),
            # state size: num_channels*16 x input_size/16 x input_size/16
            # E.g: 16, 8, 8
            nn.Conv2d(in_channels=int(out_channels), out_channels=int(out_channels), kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(int(out_channels)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            #nn.Dropout(0.2),
            # state size: num_channels*32 x input_size/32 x input_size/32
            # E.g. 512, 4, 4
            nn.Conv2d(in_channels=int(out_channels), out_channels=out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            #nn.Dropout(0.2),
            # state size: num_channels*32 x input_size/32 x input_size/32
            # E.g. 512, 2, 2
        )
        num_conv_layers = 6
        self.output_size = int(out_channels * (input_size/(2**num_conv_layers)) * (input_size/(2**num_conv_layers)))

    def forward(self, x):
        return self.convolution(x)


class Perceptron(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        """
        A two-layer perceptron.
        Used to predict the distribution parameters.
        :param input_dim: Dimensions of the input data
        :param hidden_dim: Dimensions of the hidden layer
        :param output_dim: Dimensions of the output
        """
        super(Perceptron, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            #nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim)
        )
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x):
        return self.layers(x)


class Encoder(nn.Module):
    def __init__(self, input_size, num_channels, latent_size):
        super().__init__()
        self.input_size = input_size
        self.latent_size = latent_size
        self.conv = nn.Sequential(
            # Input size: Img with 1 x 128 x 128
            nn.Conv2d(in_channels=num_channels, out_channels=8, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            # state size: 8 x 64 x 64
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            # state size: 16, 32, 32
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            # state size: 32, 16, 16
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            # state size: 64, 8, 8
            nn.Conv2d(in_channels=64, out_channels=latent_size, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(latent_size),
            nn.ReLU(),
            # state size: 128, 4, 4
        )
        num_conv_layers = 5
        conv_size = int(latent_size * (input_size/(2**num_conv_layers)) * (input_size/(2**num_conv_layers)))
        self.latent_space = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_size, latent_size),
        )

    def forward(self, x):
        compressed = self.conv(x)
        return self.latent_space(compressed)


class Decoder(nn.Module):
    def __init__(self, latent_size, num_channels, img_size):
        super().__init__()
        self.latent_size = latent_size
        num_conv_layers = 5
        self.hidden_size = int(latent_size * (img_size/(2**num_conv_layers)) * (img_size/(2**num_conv_layers)))

        self.hidden_layer = nn.Sequential(
            nn.Linear(self.latent_size, self.hidden_size),
            nn.Unflatten(1, (latent_size, int(img_size/(2**num_conv_layers)), int(img_size/(2**num_conv_layers)))),
            nn.BatchNorm2d(latent_size),
            nn.ReLU()
        )

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_channels=latent_size, out_channels=64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),

            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),

            nn.ConvTranspose2d(in_channels=32, out_channels=16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(),

            nn.ConvTranspose2d(in_channels=16, out_channels=8, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(8),
            nn.LeakyReLU(),

            nn.ConvTranspose2d(in_channels=8, out_channels=num_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_channels),
            nn.Sigmoid(),
            # Output should be (-1, num_channels, img_size, img_size)
        )

    def forward(self, x):
        hidden = self.hidden_layer(x)
        return self.deconv(hidden)

