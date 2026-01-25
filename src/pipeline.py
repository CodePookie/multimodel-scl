"""End-to-end Semantic Compression Layer pipeline.

Orchestrates extraction, merging, confidence scoring, and progressive
expansion into a single unified interface.
"""

import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog
import tiktoken

from src.confidence.gate import ConfidenceGate, GateDecision
from src.confidence.scorer import ConfidenceScorer
from src.core.merger import SemanticMerger
from src.core.schema import SemanticCore
from src.expansion.expander import ProgressiveExpander, ExpansionResult
from src.extractors.base import BaseExtractor
from src.extractors.text_extractor import TextExtractor
from src.extractors.image_extractor import ImageExtractor
from src.extractors.audio_extractor import AudioExtractor

logger = structlog.get_logger(__name__)


@dataclass
class PipelineResult:
    """Result of running the SCL pipeline.

    Attributes:
        core: The final SemanticCore.
        confidence: Final confidence score.
        latency_ms: Total processing time in milliseconds.
        memory_bytes: Peak memory usage in bytes.
        token_count: Estimated token count for LLM consumption.
        expansion_triggered: Whether expansion was performed.
        modalities_processed: List of modalities that were processed.
    """

    core: SemanticCore
    confidence: float
    latency_ms: float
    memory_bytes: int
    token_count: int
    expansion_triggered: bool
    modalities_processed: list[str] = field(default_factory=list)


class SCLPipeline:
    """Semantic Compression Layer pipeline.

    Orchestrates the full flow:
    1. Extract semantics from each modality
    2. Merge into unified semantic core
    3. Score confidence
    4. Progressively expand if needed
    5. Return compressed representation

    Example:
        >>> pipeline = SCLPipeline()
        >>> result = pipeline.process(
        ...     text="A dog sits next to a cat.",
        ...     image="path/to/image.jpg",
        ... )
        >>> print(result.core.to_json())
    """

    def __init__(
        self,
        confidence_threshold: float = 0.7,
        enable_expansion: bool = True,
        max_expansion_iterations: int = 3,
        text_model: str = "en_core_web_trf",
    ) -> None:
        """Initialize the SCL pipeline.

        Args:
            confidence_threshold: Threshold for triggering expansion.
            enable_expansion: Whether to enable progressive expansion.
            max_expansion_iterations: Max expansion attempts per modality.
            text_model: spaCy model for text extraction. Defaults to en_core_web_trf.
        """
        self.confidence_threshold = confidence_threshold
        self.enable_expansion = enable_expansion
        self.max_expansion_iterations = max_expansion_iterations
        self.text_model = text_model

        # Initialize extractors (lazy-loaded)
        self._extractors: dict[str, BaseExtractor] = {}
        self.merger = SemanticMerger()
        self.scorer = ConfidenceScorer()
        self.gate = ConfidenceGate(threshold=confidence_threshold)

        # Token counter
        try:
            self._tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._tokenizer = None

    @property
    def extractors(self) -> dict[str, BaseExtractor]:
        """Lazy-load extractors on first access."""
        if not self._extractors:
            self._extractors = {
                "text": TextExtractor(model_name=self.text_model),
                "image": ImageExtractor(),
                "audio": AudioExtractor(),
            }
        return self._extractors

    def process(
        self,
        text: str | None = None,
        image: str | Path | Any | None = None,
        audio: Any | None = None,
        expected_modalities: list[str] | None = None,
    ) -> PipelineResult:
        """Process multimodal input through the SCL pipeline.

        Args:
            text: Text input string.
            image: Image path, URL, or numpy array.
            audio: Audio data (placeholder for now).
            expected_modalities: Modalities that should be present.

        Returns:
            PipelineResult with semantic core and metrics.
        """
        start_time = time.perf_counter()
        tracemalloc.start()

        raw_data: dict[str, Any] = {}
        extractions: list[tuple[list, list]] = []
        modalities_processed: list[str] = []

        # Extract from available modalities
        if text is not None:
            entities, relations = self.extractors["text"].extract(text)
            extractions.append((entities, relations))
            raw_data["text"] = text
            modalities_processed.append("text")

        if image is not None:
            entities, relations = self.extractors["image"].extract(image)
            extractions.append((entities, relations))
            raw_data["image"] = image
            modalities_processed.append("image")

        if audio is not None:
            entities, relations = self.extractors["audio"].extract(audio)
            extractions.append((entities, relations))
            raw_data["audio"] = audio
            modalities_processed.append("audio")

        if not extractions:
            logger.warning("no_input_provided")
            return PipelineResult(
                core=SemanticCore(),
                confidence=0.0,
                latency_ms=0.0,
                memory_bytes=0,
                token_count=0,
                expansion_triggered=False,
            )

        # Merge extractions
        core = self.merger.merge(extractions, modalities=modalities_processed)

        # Score confidence and check gate
        decision = self.gate.evaluate(
            core, expected_modalities=expected_modalities
        )
        expansion_triggered = False

        # Progressive expansion if needed
        if self.enable_expansion and decision.should_expand:
            expander = ProgressiveExpander(
                self.extractors,
                threshold=self.confidence_threshold,
                max_iterations=self.max_expansion_iterations,
            )
            expansion_result = expander.expand(core, raw_data, decision)
            core = expansion_result.core
            expansion_triggered = True
            decision = self.gate.evaluate(core)

        # Compute final metrics
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        token_count = self._estimate_tokens(core)

        # Update core metadata
        core.meta.processing_latency_ms = elapsed_ms
        core.meta.token_count = token_count

        result = PipelineResult(
            core=core,
            confidence=decision.overall_confidence,
            latency_ms=elapsed_ms,
            memory_bytes=peak,
            token_count=token_count,
            expansion_triggered=expansion_triggered,
            modalities_processed=modalities_processed,
        )

        logger.info(
            "pipeline_complete",
            modalities=modalities_processed,
            entities=len(core.entities),
            relations=len(core.relations),
            confidence=round(result.confidence, 3),
            latency_ms=round(elapsed_ms, 2),
            tokens=token_count,
            expansion=expansion_triggered,
        )

        return result

    def _estimate_tokens(self, core: SemanticCore) -> int:
        """Estimate token count for the semantic core.

        Args:
            core: The semantic core.

        Returns:
            Estimated token count.
        """
        if self._tokenizer is None:
            # Rough estimate: 4 chars per token
            json_str = core.to_json()
            return len(json_str) // 4

        json_str = core.to_json()
        return len(self._tokenizer.encode(json_str))

    def process_batch(
        self, inputs: list[dict[str, Any]]
    ) -> list[PipelineResult]:
        """Process multiple inputs in batch.

        Args:
            inputs: List of dictionaries with text/image/audio keys.

        Returns:
            List of PipelineResults.
        """
        results = []
        for i, inp in enumerate(inputs):
            logger.debug("processing_batch_item", index=i, total=len(inputs))
            result = self.process(
                text=inp.get("text"),
                image=inp.get("image"),
                audio=inp.get("audio"),
            )
            results.append(result)
        return results


def main() -> None:
    """CLI entry point for testing the pipeline."""
    import argparse

    parser = argparse.ArgumentParser(description="SCL Pipeline")
    parser.add_argument("--text", type=str, help="Text input")
    parser.add_argument("--image", type=str, help="Image path")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--no-expansion", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Set seed for reproducibility
    import random
    import numpy as np

    random.seed(args.seed)
    np.random.seed(args.seed)

    pipeline = SCLPipeline(
        confidence_threshold=args.threshold,
        enable_expansion=not args.no_expansion,
    )

    result = pipeline.process(text=args.text, image=args.image)

    print("\n=== Semantic Core ===")
    print(result.core.to_json())
    print(f"\nConfidence: {result.confidence:.3f}")
    print(f"Latency: {result.latency_ms:.2f}ms")
    print(f"Tokens: {result.token_count}")
    print(f"Expansion: {result.expansion_triggered}")


if __name__ == "__main__":
    main()
