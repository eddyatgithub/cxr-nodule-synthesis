"""Network definitions needed for inference.

GlobalGenerator: global generator of pix2pixHD (NVIDIA, BSD licence, see THIRD_PARTY_NOTICES.md) in which every transposed
  convolution of the upsampling path is replaced by Upsample(x2, bilinear, align_corners=True) + Conv2d(3x3). Layer names match a
  checkpoint trained with pix2pixhd/train.sh (input_nc=1, output_nc=1, ngf=64, n_downsample_global=4, n_blocks_global=9, norm=batch).
PretrainedUNet: lung segmentation network of https://github.com/IlliaOvcharenko/lung-segmentation (MIT licence), VGG-11 encoder.
  Its published weights (models/unet-6v.pt) are used without further training.
"""
import functools
import torch
import torch.nn as nn
import torchvision


class ResnetBlock(nn.Module):
    def __init__(self, dim, norm_layer, activation=nn.ReLU(True)):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3), norm_layer(dim), activation,
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3), norm_layer(dim))

    def forward(self, x):
        return x + self.conv_block(x)


class GlobalGenerator(nn.Module):
    def __init__(self, input_nc=1, output_nc=1, ngf=64, n_downsampling=4, n_blocks=9,
                 norm_layer=functools.partial(nn.BatchNorm2d, affine=True)):
        super().__init__()
        act = nn.ReLU(True)
        m = [nn.ReflectionPad2d(3), nn.Conv2d(input_nc, ngf, 7), norm_layer(ngf), act]
        for i in range(n_downsampling):
            k = 2 ** i
            m += [nn.Conv2d(ngf * k, ngf * k * 2, 3, stride=2, padding=1), norm_layer(ngf * k * 2), act]
        k = 2 ** n_downsampling
        m += [ResnetBlock(ngf * k, norm_layer, act) for _ in range(n_blocks)]
        for i in range(n_downsampling):
            k = 2 ** (n_downsampling - i)
            m += [nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                  nn.Conv2d(ngf * k, ngf * k // 2, 3, padding=1), norm_layer(ngf * k // 2), act]
        m += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, 7), nn.Tanh()]
        self.model = nn.Sequential(*m)

    def forward(self, x):
        return self.model(x)


class _Block(nn.Module):
    def __init__(self, cin, cmid, cout, bn=True):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cmid, 3, padding=1); self.conv2 = nn.Conv2d(cmid, cout, 3, padding=1)
        self.batch_norm = bn
        if bn:
            self.bn1 = nn.BatchNorm2d(cmid); self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x):
        x = self.conv1(x); x = self.bn1(x) if self.batch_norm else x; x = torch.relu(x)
        x = self.conv2(x); x = self.bn2(x) if self.batch_norm else x
        return torch.relu(x)


class PretrainedUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=2, batch_norm=True, upscale_mode='bilinear'):
        super().__init__()
        self.upscale_mode = upscale_mode
        self.init_conv = nn.Conv2d(in_channels, 3, 1)
        enc = torchvision.models.vgg11(weights=None).features
        self.conv1, self.conv2, self.conv3, self.conv3s = enc[0], enc[3], enc[6], enc[8]
        self.conv4, self.conv4s, self.conv5, self.conv5s = enc[11], enc[13], enc[16], enc[18]
        self.center = _Block(512, 512, 256, batch_norm)
        self.dec5 = _Block(512 + 256, 512, 256, batch_norm)
        self.dec4 = _Block(512 + 256, 512, 128, batch_norm)
        self.dec3 = _Block(256 + 128, 256, 64, batch_norm)
        self.dec2 = _Block(128 + 64, 128, 32, batch_norm)
        self.dec1 = _Block(64 + 32, 64, 32, batch_norm)
        self.out = nn.Conv2d(32, out_channels, 1)

    def up(self, x, size):
        return nn.functional.interpolate(x, size=size, mode=self.upscale_mode)

    def forward(self, x):
        r, d = torch.relu, lambda t: nn.functional.max_pool2d(t, 2)
        e1 = r(self.conv1(r(self.init_conv(x))))
        e2 = r(self.conv2(d(e1)))
        e3 = r(self.conv3s(r(self.conv3(d(e2)))))
        e4 = r(self.conv4s(r(self.conv4(d(e3)))))
        e5 = r(self.conv5s(r(self.conv5(d(e4)))))
        c = self.center(d(e5))
        x = self.dec5(torch.cat([self.up(c, e5.shape[-2:]), e5], 1))
        x = self.dec4(torch.cat([self.up(x, e4.shape[-2:]), e4], 1))
        x = self.dec3(torch.cat([self.up(x, e3.shape[-2:]), e3], 1))
        x = self.dec2(torch.cat([self.up(x, e2.shape[-2:]), e2], 1))
        x = self.dec1(torch.cat([self.up(x, e1.shape[-2:]), e1], 1))
        return self.out(x)


def load_generator(path, device='cuda', bn_mode='eval'):
    """bn_mode='eval' uses the accumulated batch-normalisation statistics (all augmentation experiments). bn_mode='train' normalises each
    patch with its own statistics, as the original pix2pixHD test.py does because it never calls .eval()."""
    g = GlobalGenerator()
    sd = torch.load(path, map_location='cpu', weights_only=True)
    g.load_state_dict(sd, strict=True)
    g.to(device)
    g.train() if bn_mode == 'train' else g.eval()
    return g


def load_unet(path, device='cuda'):
    u = PretrainedUNet()
    u.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return u.to(device).eval()
