"""CLIP-style baseline for comparison.

Implements an embedding-first multimodal pipeline using CLIP for
alignment. This serves as a baseline to compare against SCL.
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
class CLIPBaselineResult:
    """Result from CLIP baseline processing.

    Attributes:
        text_embedding: Text embedding vector.
        image_embedding: Image embedding vector.
        similarity: Cosine similarity between modalities.
        latency_ms: Processing time.
        memory_bytes: Peak memory usage.
        storage_bytes: Storage required for embeddings.
    """

    text_embedding: np.ndarray | None
    image_embedding: np.ndarray | None
    similarity: float
    latency_ms: float
    memory_bytes: int
    storage_bytes: int


class CLIPBaseline:
    """CLIP-based embedding alignment baseline.

    Encodes text and images into a shared embedding space using CLIP,
    then measures alignment via cosine similarity.

    This represents the traditional embedding-first approach that SCL
    aims to improve upon.

    Example:
        >>> baseline = CLIPBaseline()
        >>> result = baseline.process(
        ...     text="A dog playing in the park",
        ...     image="dog.jpg"
        ... )
        >>> print(f"Similarity: {result.similarity}")
    """

    def __init__(self, model_name: str = "ViT-B/32") -> None:
        """Initialize CLIP baseline.

        Args:
            model_name: CLIP model variant to use.
        """
        self.model_name = model_name
        self._model = None
        self._preprocess = None
        self._device = "cpu"

    def _load_model(self) -> None:
        """Lazy-load CLIP model."""
        if self._model is not None:
            return

        try:
            import torch
            import clip

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model, self._preprocess = clip.load(
                self.model_name, device=self._device
            )
            logger.info("clip_model_loaded", model=self.model_name, device=self._device)
        except ImportError:
            logger.error(
                "clip_not_installed",
                message="Install with: pip install git+https://github.com/openai/CLIP.git",
            )
            raise

    def process(
        self,
        text: str | None = None,
        image: str | Path | None = None,
    ) -> CLIPBaselineResult:
        """Process inputs through CLIP embedding pipeline.

        Args:
            text: Text input string.
            image: Image path.

        Returns:
            CLIPBaselineResult with embeddings and metrics.
        """
        start_time = time.perf_counter()
        tracemalloc.start()

        self._load_model()

        import torch
        from PIL import Image

        text_embedding = None
        image_embedding = None

        # Encode text
        if text is not None:
            import clip

            text_tokens = clip.tokenize([text]).to(self._device)
            with torch.no_grad():
                text_embedding = self._model.encode_text(text_tokens)
                text_embedding = text_embedding.cpu().numpy().flatten()

        # Encode image
        if image is not None:
            img = Image.open(image)
            img_tensor = self._preprocess(img).unsqueeze(0).to(self._device)
            with torch.no_grad():
                image_embedding = self._model.encode_image(img_tensor)
                image_embedding = image_embedding.cpu().numpy().flatten()

        # Compute similarity
        similarity = 0.0
        if text_embedding is not None and image_embedding is not None:
            similarity = self._cosine_similarity(text_embedding, image_embedding)

        # Compute metrics
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        # Storage: embedding size in bytes
        storage = 0
        if text_embedding is not None:
            storage += text_embedding.nbytes
        if image_embedding is not None:
            storage += image_embedding.nbytes

        result = CLIPBaselineResult(
            text_embedding=text_embedding,
            image_embedding=image_embedding,
            similarity=similarity,
            latency_ms=elapsed_ms,
            memory_bytes=peak,
            storage_bytes=storage,
        )

        logger.info(
            "clip_baseline_complete",
            similarity=round(similarity, 4),
            latency_ms=round(elapsed_ms, 2),
            storage_kb=round(storage / 1024, 2),
        )

        return result

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))


def main() -> None:
    """CLI entry point for CLIP baseline."""
    import argparse

    parser = argparse.ArgumentParser(description="CLIP Baseline")
    parser.add_argument("--text", type=str, help="Text input")
    parser.add_argument("--image", type=str, help="Image path")
    args = parser.parse_args()

    baseline = CLIPBaseline()
    result = baseline.process(text=args.text, image=args.image)

    print(f"\nSimilarity: {result.similarity:.4f}")
    print(f"Latency: {result.latency_ms:.2f}ms")
    print(f"Storage: {result.storage_bytes / 1024:.2f}KB")


if __name__ == "__main__":
    main()
