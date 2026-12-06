import torch
import torch.nn.functional as F
from incliscope.models.modules import Encoder, Decoder
from lightning.pytorch.cli import LightningModule
from pathlib import Path


class GalaxyAutoEncoder(LightningModule):
    def __init__(self,
                 img_size : int,
                 num_channels : int,
                 latent_size : int,
                 encoder_state : Path = None):
        super().__init__()
        self.img_size = img_size
        self.num_channels = num_channels
        self.latent_size = latent_size

        self.encoder = Encoder(img_size, num_channels, latent_size)
        self.decoder = Decoder(latent_size, num_channels, img_size)

        if encoder_state:
            self.encoder.load_state_dict(torch.load(encoder_state))
            self.encoder.zero_grad()

    def forward(self, x):
        l = self.encoder(x)
        return self.decoder(l)

    def training_step(self, batch, batch_idx):
        id_str, img, _, _ = batch
        img_recon = self.forward(img)
        loss = F.mse_loss(img_recon, img)
        self.log("ae_loss", loss, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        id_str, img, _, _ = batch
        img_recon = self.forward(img)
        loss = F.mse_loss(img_recon, img)

        self.logger.experiment.add_image("Original Image", img[0], batch_idx, dataformats="CHW")
        self.logger.experiment.add_image("Reconstructed Image", img_recon[0], batch_idx, dataformats="CHW")
        self.log("ae_test_loss", loss)
