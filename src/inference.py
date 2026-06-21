"""Inference module for the Brain MRI Decision Support System.

Loads a pre-trained brain segmentation U-Net from torch.hub and runs it
locally. No external inference APIs are used. Device selection is dynamic
and falls back to CPU gracefully when ROCm / DirectML / CUDA is unavailable.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

# Pre-trained U-Net trained on FLAIR brain MRI (LGG segmentation).
# Input : 3-channel image, Output: 1-channel probability mask.
_HUB_REPO = "mateuszbuda/brain-segmentation-pytorch"
_HUB_MODEL = "unet"


def select_device(prefer_gpu: bool = True) -> torch.device:
    """Pick the best available compute device, falling back to CPU safely.

    Order of preference: CUDA/ROCm (exposed via torch.cuda) -> DirectML
    (torch_directml, common for AMD on Windows) -> CPU.
    """
    if not prefer_gpu:
        return torch.device("cpu")

    # ROCm presents itself through the CUDA API in PyTorch builds.
    try:
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            logger.info("Using CUDA/ROCm device: %s", name)
            return torch.device("cuda")
    except Exception as exc:  # pragma: no cover - hardware dependent
        logger.warning("CUDA/ROCm probe failed (%s); trying other backends.", exc)

    # DirectML backend (AMD/Intel GPUs on Windows via torch-directml).
    try:
        import torch_directml  # type: ignore

        dml = torch_directml.device()
        logger.info("Using DirectML device.")
        return dml
    except Exception:
        logger.info("DirectML not available; falling back to CPU.")

    logger.info("Using CPU device.")
    return torch.device("cpu")


class BrainSegmenter:
    """Wraps the pre-trained brain-segmentation U-Net for local inference."""

    def __init__(self, device: torch.device | None = None, prefer_gpu: bool = True):
        self.device = device if device is not None else select_device(prefer_gpu)
        self.model = self._load_model()

    def _load_model(self) -> torch.nn.Module:
        """Load the pre-trained U-Net from torch.hub and set it to eval mode."""
        try:
            model = torch.hub.load(
                _HUB_REPO,
                _HUB_MODEL,
                in_channels=3,
                out_channels=1,
                init_features=32,
                pretrained=True,
                trust_repo=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load pre-trained model '{_HUB_REPO}:{_HUB_MODEL}'. "
                "Ensure network access for the first download (cached afterwards) "
                f"and a compatible torch version. Original error: {exc}"
            ) from exc

        try:
            model.to(self.device)
        except Exception as exc:  # pragma: no cover - hardware dependent
            logger.warning(
                "Could not move model to %s (%s); retrying on CPU.",
                self.device,
                exc,
            )
            self.device = torch.device("cpu")
            model.to(self.device)

        model.eval()
        logger.info("Model loaded and set to eval mode on %s.", self.device)
        return model

    @torch.no_grad()
    def predict(self, tensor: torch.Tensor) -> torch.Tensor:
        """Run a forward pass and return a probability mask.

        Args:
            tensor: input of shape (1, 3, H, W) or (3, H, W).

        Returns:
            A CPU float tensor of shape (H, W) with values in [0, 1].
        """
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.dim() != 4:
            raise ValueError(
                f"Expected input of shape (1, 3, H, W); got {tuple(tensor.shape)}."
            )

        tensor = tensor.to(self.device)
        logits = self.model(tensor)
        probs = torch.sigmoid(logits)
        return probs.squeeze().detach().cpu()
