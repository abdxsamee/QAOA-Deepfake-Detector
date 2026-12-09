"""Stage 1: deep feature extraction with a ResNet-18 backbone (512-d, or 1920-d multi-layer)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMG_SIZE = 224
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]
FEATURE_DIM = 512


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_transform(size: int = IMG_SIZE):
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
        ]
    )


MODES = ("last", "multi", "multi_freq")
# Channels of ResNet-18 stages layer1..layer4
_STAGE_CHANNELS = (64, 128, 256, 512)

# multi_freq works at 256 px (the dataset's native size, so no resampling blur) and adds spectrum features.
FREQ_SIZE = 256
RADIAL_BINS = 64
_N_FREQ = RADIAL_BINS + FREQ_SIZE // 2 + FREQ_SIZE // 2  # radial + horizontal axis + vertical axis = 320


def feature_dim(mode: str) -> int:
    """512 for 'last'; 1920 for 'multi' (mean+std of 4 stages); 2240 for 'multi_freq' (1920 + 320 spectrum)."""
    if mode == "last":
        return 512
    multi = 2 * sum(_STAGE_CHANNELS)
    return multi + (_N_FREQ if mode == "multi_freq" else 0)


def _radial_matrix(h: int, w: int, bins: int) -> torch.Tensor:
    """(h*w, bins) matrix that averages a centred 2-D spectrum over rings of equal frequency."""
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - h // 2) ** 2 + (xx - w // 2) ** 2) / (min(h, w) / 2)
    idx = np.floor(r * bins).astype(int)
    m = np.zeros((h * w, bins), dtype=np.float32)
    ok = (idx >= 0) & (idx < bins)  # corners beyond the Nyquist circle are ignored
    m[np.flatnonzero(ok.ravel()), idx[ok]] = 1.0
    m /= np.maximum(m.sum(axis=0, keepdims=True), 1.0)
    return torch.from_numpy(m)


def spectrum_features(x: torch.Tensor, radial: torch.Tensor) -> torch.Tensor:
    """Log power spectrum summaries of a (B, 3, H, W) batch -> (B, 320).

    GAN / diffusion up-sampling leaves periodic traces in the frequency domain that are weak in pixel space
    and mostly invisible to an ImageNet CNN. We keep (1) the azimuthally averaged spectrum, and
    (2) the spectrum along the horizontal and vertical frequency axes, where grid artefacts show up as peaks.
    """
    b, _, h, w = x.shape
    g = x.mean(dim=1)
    g = g - g.mean(dim=(1, 2), keepdim=True)
    win = torch.hann_window(h, periodic=False, device=x.device)[:, None] * \
        torch.hann_window(w, periodic=False, device=x.device)[None, :]
    f = torch.fft.fftshift(torch.fft.fft2(g * win), dim=(-2, -1))
    logp = torch.log(f.real ** 2 + f.imag ** 2 + 1e-8)  # (B, H, W)
    ring = logp.reshape(b, -1) @ radial  # (B, bins)
    horiz = logp.mean(dim=1)[:, w // 2:]  # profile along horizontal frequency (non-negative half)
    vert = logp.mean(dim=2)[:, h // 2:]
    return torch.cat([ring, horiz, vert], dim=1)


class FeatureExtractor:
    """ResNet-18 feature extractor.

    mode="last":  final 512-d embedding (high-level semantics).
    mode="multi": mean AND standard deviation (over space) of the output of all four residual
                  stages -> 1920-d. Early stages respond to fine texture and blending traces that
                  generators leave behind, which the final embedding largely discards; the
                  spatial std captures how uneven those responses are across the face.
    mode="multi_freq": "multi" computed on the 256 px image without down-scaling to 224 (resizing blurs
                  exactly the fine traces we look for), plus 320 frequency-spectrum features -> 2240-d.
    """

    def __init__(self, device: torch.device | None = None, pretrained: bool = True, mode: str = "last"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.device = device or get_device()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=weights)
        net.fc = nn.Identity()
        self.net = net.eval().to(self.device)
        self.img_size = FREQ_SIZE if mode == "multi_freq" else IMG_SIZE
        self.transform = get_transform(self.img_size)
        self._radial = None
        if mode == "multi_freq":
            self._radial = _radial_matrix(FREQ_SIZE, FREQ_SIZE, RADIAL_BINS).to(self.device)

    @torch.no_grad()
    def extract_batch(self, batch: torch.Tensor) -> np.ndarray:
        x = batch.to(self.device)
        if self.mode == "last":
            return self.net(x).cpu().numpy().astype(np.float32)
        n = self.net
        freq = spectrum_features(x, self._radial) if self.mode == "multi_freq" else None
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        parts = []
        for stage in (n.layer1, n.layer2, n.layer3, n.layer4):
            x = stage(x)
            parts.append(x.mean(dim=(2, 3)))
            parts.append(x.std(dim=(2, 3)))
        if freq is not None:
            parts.append(freq)
        return torch.cat(parts, dim=1).cpu().numpy().astype(np.float32)

    def extract_image(self, pil_image: Image.Image) -> np.ndarray:
        x = self.transform(pil_image.convert("RGB")).unsqueeze(0)
        return self.extract_batch(x)[0]


class _ImageDataset(torch.utils.data.Dataset):
    def __init__(self, files, transform, size=IMG_SIZE):
        self.files = files
        self.transform = transform
        self.size = size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        try:
            with Image.open(self.files[i]) as im:
                return self.transform(im.convert("RGB"))
        except Exception:  # unreadable file: keep ordering intact with a blank image
            return torch.zeros(3, self.size, self.size)


def extract_features(files, extractor: FeatureExtractor, batch_size=64, num_workers=2, desc="features"):
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    loader = DataLoader(
        _ImageDataset(files, extractor.transform, extractor.img_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=extractor.device.type == "cuda",
    )
    chunks = []
    for batch in tqdm(loader, desc=desc):
        chunks.append(extractor.extract_batch(batch))
    return np.concatenate(chunks, axis=0)
