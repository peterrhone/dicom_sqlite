"""The 2D U-Net used in the data_prep_and_training_*.ipynb notebooks (copied verbatim)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.encoder1 = self.conv_block(in_channels, 64)
        self.encoder2 = self.conv_block(64, 128)
        self.encoder3 = self.conv_block(128, 256)
        self.encoder4 = self.conv_block(256, 512)
        self.bottleneck = self.conv_block(512, 1024)
        self.upconv4 = self.upconv(1024, 512)
        self.decoder4 = self.conv_block(1024, 512)
        self.upconv3 = self.upconv(512, 256)
        self.decoder3 = self.conv_block(512, 256)
        self.upconv2 = self.upconv(256, 128)
        self.decoder2 = self.conv_block(256, 128)
        self.upconv1 = self.upconv(128, 64)
        self.decoder1 = self.conv_block(128, 64)
        self.conv_last = nn.Conv2d(64, out_channels, kernel_size=1)

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

    def upconv(self, in_channels, out_channels):
        return nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def pad_and_concat(self, dec, enc):
        dec_h, dec_w = dec.size()[2:]
        enc_h, enc_w = enc.size()[2:]
        if dec_h < enc_h:
            dec = F.pad(dec, (0, 0, 0, enc_h - dec_h))
        elif dec_h > enc_h:
            enc = F.pad(enc, (0, 0, 0, dec_h - enc_h))
        if dec_w < enc_w:
            dec = F.pad(dec, (0, enc_w - dec_w, 0, 0))
        elif dec_w > enc_w:
            enc = F.pad(enc, (0, dec_w - enc_w, 0, 0))
        return torch.cat((dec, enc), dim=1)

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(F.max_pool2d(enc1, 2))
        enc3 = self.encoder3(F.max_pool2d(enc2, 2))
        enc4 = self.encoder4(F.max_pool2d(enc3, 2))
        bottleneck = self.bottleneck(F.max_pool2d(enc4, 2))
        dec4 = self.decoder4(self.pad_and_concat(self.upconv4(bottleneck), enc4))
        dec3 = self.decoder3(self.pad_and_concat(self.upconv3(dec4), enc3))
        dec2 = self.decoder2(self.pad_and_concat(self.upconv2(dec3), enc2))
        dec1 = self.decoder1(self.pad_and_concat(self.upconv1(dec2), enc1))
        return self.conv_last(dec1)
