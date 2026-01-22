"""Embedding-only baseline (no semantic compression).

Processes all modalities at full resolution without semantic extraction.
This represents the naive approach that SCL improves upon.
"""

import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class EmbeddingOnlyResult:
    """Result from embedding-only baseline.

    Attributes:
        embeddings: Dictionary of modality -> embedding.
        total_dimensions: Total embedding dimensions across all modalities.
        latency_ms: Processing time.
        memory_bytes: Peak memory usage.
        storage_bytes: Storage required for all embeddings.
    """

    embeddings: dict[str, np.ndarray]
    total_dimensions: int
    latency_ms: float
    memory_bytes: int
    storage_bytes: int


class EmbeddingOnlyBaseline:
    """Baseline that embeds everything at full resolution.

    No semantic compression, no confidence gating, no progressive expansion.
    Every modality is fully encoded into dense vectors.

    This serves as a worst-case baseline for:
    - Storage efficiency (SCL should use less)
    - Latency (SCL should be faster for most inputs)
    - Token count (SCL should produce fewer tokens)

    Example:
        >>> baseline = EmbeddingOnlyBaseline()
        >>> result = baseline.process(text="Hello world", image="photo.jpg")
    """

    def __init__(self) -> None:
        """Initialize the embedding-only baseline."""
        self._text_model = None
        self._image_model = None

    def _load_text_model(self) -> Any:
        """Load text embedding model."""
        if self._text_model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._text_model = SentenceTransformer("all-MiniLM-L6-v2")
                logger.info("text_embedding_model_loaded")
            except ImportError:
                logger.warning("sentence_transformers_not_installed")
                self._text_model = "fallback"
        return self._text_model

    def _load_image_model(self) -> Any:
        """Load image embedding model."""
        if self._image_model is None:
            try:
                from torchvision import models, transforms
                import torch

                self._image_model = models.resnet50(pretrained=True)
                self._image_model.eval()
                self._image_transforms = transforms.Compose([
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ])
                logger.info("image_embedding_model_loaded")
            except ImportError:
                logger.warning("torchvision_not_installed")
                self._image_model = "fallback"
        return self._image_model

    def process(
        self,
        text: str | None = None,
        image: str | Path | None = None,
        audio: Any | None = None,
    ) -> EmbeddingOnlyResult:
        """Embed all inputs at full resolution.

        Args:
            text: Text input.
            image: Image path.
            audio: Audio data (placeholder).

        Returns:
            EmbeddingOnlyResult with all embeddings.
        """
        start_time = time.perf_counter()
        tracemalloc.start()

        embeddings: dict[str, np.ndarray] = {}

        # Embed text
        if text is not None:
            text_emb = self._embed_text(text)
            embeddings["text"] = text_emb

        # Embed image
        if image is not None:
            image_emb = self._embed_image(image)
            embeddings["image"] = image_emb

        # Audio placeholder
        if audio is not None:
            # Placeholder: random embedding
            embeddings["audio"] = np.random.randn(512).astype(np.float32)

        # Compute metrics
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        total_dims = sum(emb.shape[0] for emb in embeddings.values())
        storage = sum(emb.nbytes for emb in embeddings.values())

        result = EmbeddingOnlyResult(
            embeddings=embeddings,
            total_dimensions=total_dims,
            latency_ms=elapsed_ms,
            memory_bytes=peak,
            storage_bytes=storage,
        )

        logger.info(
            "embedding_only_complete",
            modalities=list(embeddings.keys()),
            total_dims=total_dims,
            latency_ms=round(elapsed_ms, 2),
            storage_kb=round(storage / 1024, 2),
        )

        return result

    def _embed_text(self, text: str) -> np.ndarray:
        """Embed text using sentence transformer."""
        model = self._load_text_model()

        if model == "fallback":
            # Fallback: hash-based pseudo-embedding
            import hashlib

            h = hashlib.sha256(text.encode()).digest()
            return np.frombuffer(h, dtype=np.float32)

        embedding = model.encode(text)
        return np.array(embedding, dtype=np.float32)

    def _embed_image(self, image: str | Path) -> np.ndarray:
        """Embed image using ResNet."""
        model = self._load_image_model()

        if model == "fallback":
            # Fallback: random embedding
            return np.random.randn(2048).astype(np.float32)

        from PIL import Image
        import torch

        img = Image.open(image).convert("RGB")
        img_tensor = self._image_transforms(img).unsqueeze(0)

        with torch.no_grad():
            # Get features before final classification layer
            features = []

            def hook(module: Any, input: Any, output: Any) -> None:
                features.append(output.flatten().numpy())

            handle = model.avgpool.register_forward_hook(hook)
            model(img_tensor)
            handle.remove()

        return np.array(features[0], dtype=np.float32)


def main() -> None:
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Embedding-only Baseline")
    parser.add_argument("--text", type=str, help="Text input")
    parser.add_argument("--image", type=str, help="Image path")
    args = parser.parse_args()

    baseline = EmbeddingOnlyBaseline()
    result = baseline.process(text=args.text, image=args.image)

    print(f"\nDimensions: {result.total_dimensions}")
    print(f"Latency: {result.latency_ms:.2f}ms")
    print(f"Storage: {result.storage_bytes / 1024:.2f}KB")


if __name__ == "__main__":
    main()
