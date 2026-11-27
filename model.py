"""Uçta (Edge) IoMT saldırı tespiti için hafif Depthwise-Separable 1D-CNN mimarisi."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv1d(nn.Module):
    """Düşük parametre ve düşük FLOP maliyeti için Depthwise + Pointwise 1D evrişim bloğu."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv1d(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_ch,
            bias=False,
        )
        self.pointwise = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class OnnxSafeAdaptiveMaxPool1d(nn.Module):
    """Her girdi uzunluğunda (ör. 34 özellik -> L=8 -> 5) ONNX'e sorunsuz aktarılan AdaptiveMaxPool1d."""

    def __init__(self, output_size: int) -> None:
        super().__init__()
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[-1]
        out_sz = self.output_size
        if length % out_sz == 0:
            stride = length // out_sz
            return F.max_pool1d(x, kernel_size=stride, stride=stride)
        bins = []
        for i in range(out_sz):
            start = (i * length) // out_sz
            end = ((i + 1) * length + out_sz - 1) // out_sz
            bins.append(x[:, :, start:end].amax(dim=-1, keepdim=True))
        return torch.cat(bins, dim=-1)


class EdgeIoMT1DCNN(nn.Module):
    """Giyilebilir/Tıbbi IoT ağ geçitleri için kompakt 1D-CNN saldırı tespit modeli.

    Özellikler:
    - Depthwise-Separable 1D evrişimler ile düşük parametre ve hızlı CPU/ONNX çıkarımı.
    - ReLU aktivasyonu ile INT8 quantization / ONNX Runtime uyumlu.
    - AdaptiveMaxPool1d(5) + Flatten yapısı ile tablo öznitelik bölgelerinin
      (akış başlığı, TCP bayrakları, protokoller, paket istatistikleri) konumsal bilgisini korur.
    - Hiperparametre optimizasyonu için base_channels, kernel_size, fc_dim ve dropout ayarlanabilir.
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        dropout: float = 0.25,
        base_channels: int = 32,
        kernel_size: int = 3,
        fc_dim: int = 96,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.kernel_size = kernel_size
        self.fc_dim = fc_dim

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 3
        c4 = base_channels * 2
        stem_pad = kernel_size // 2

        # Giriş: (B, 1, F)
        self.stem = nn.Sequential(
            nn.Conv1d(1, c1, kernel_size=kernel_size, padding=stem_pad, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
        )

        self.block1 = nn.Sequential(
            DepthwiseSeparableConv1d(c1, c2, kernel_size=kernel_size),
            nn.MaxPool1d(kernel_size=2),
        )
        self.block2 = nn.Sequential(
            DepthwiseSeparableConv1d(c2, c3, kernel_size=kernel_size),
            nn.MaxPool1d(kernel_size=2),
        )
        self.block3 = nn.Sequential(
            DepthwiseSeparableConv1d(c3, c4, kernel_size=kernel_size),
            OnnxSafeAdaptiveMaxPool1d(5),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c4 * 5, fc_dim, bias=False),
            nn.BatchNorm1d(fc_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(fc_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Girdi (B, F) gelirse otomatik olarak (B, 1, F) şekline getir
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)


class WeightedFocalLoss(nn.Module):
    """Sınıf ağırlıklı Cross-Entropy / Focal Loss (opsiyonel label smoothing destekli)."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 0.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        if self.gamma <= 0.0:
            return ce.mean()
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        focal = ((1.0 - pt) ** self.gamma) * ce
        return focal.mean()


def count_parameters(model: nn.Module) -> int:
    """Eğitilebilir toplam parametre sayısını döndürür."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
