"""Tests for the SCL pipeline."""

import pytest

from src.pipeline import SCLPipeline, PipelineResult
from src.core.schema import SemanticCore


class TestSCLPipeline:
    """Tests for SCLPipeline."""

    @pytest.fixture
    def pipeline(self) -> SCLPipeline:
        """Create a pipeline instance."""
        return SCLPipeline(confidence_threshold=0.5, enable_expansion=False, text_model="en_core_web_sm")

    def test_pipeline_initialization(self, pipeline: SCLPipeline) -> None:
        """Pipeline initializes with correct defaults."""
        assert pipeline.confidence_threshold == 0.5
        assert pipeline.enable_expansion is False

    def test_process_text_only(self, pipeline: SCLPipeline) -> None:
        """Process text-only input."""
        result = pipeline.process(text="John works at Google in New York.")

        assert isinstance(result, PipelineResult)
        assert isinstance(result.core, SemanticCore)
        assert result.latency_ms > 0
        assert "text" in result.modalities_processed

    def test_process_empty_input(self, pipeline: SCLPipeline) -> None:
        """Empty input returns empty result."""
        result = pipeline.process()

        assert len(result.core.entities) == 0
        assert result.confidence == 0.0

    def test_process_returns_confidence(self, pipeline: SCLPipeline) -> None:
        """Pipeline returns confidence score."""
        result = pipeline.process(text="A simple sentence.")

        assert 0 <= result.confidence <= 1

    def test_process_returns_token_count(self, pipeline: SCLPipeline) -> None:
        """Pipeline estimates token count."""
        result = pipeline.process(text="Hello world.")

        assert result.token_count >= 0

    def test_expansion_disabled(self, pipeline: SCLPipeline) -> None:
        """Expansion is not triggered when disabled."""
        result = pipeline.process(text="Test input.")

        assert result.expansion_triggered is False

    def test_modalities_tracked(self, pipeline: SCLPipeline) -> None:
        """Processed modalities are tracked."""
        result = pipeline.process(text="Hello")

        assert "text" in result.modalities_processed

    def test_metadata_updated(self, pipeline: SCLPipeline) -> None:
        """Core metadata is updated after processing."""
        result = pipeline.process(text="Test")

        assert result.core.meta.processing_latency_ms > 0
        assert result.core.meta.token_count >= 0


class TestPipelineWithExpansion:
    """Tests for pipeline with expansion enabled."""

    @pytest.fixture
    def pipeline_with_expansion(self) -> SCLPipeline:
        """Create a pipeline with expansion enabled."""
        return SCLPipeline(
            confidence_threshold=0.99,  # Very high to trigger expansion
            enable_expansion=True,
            max_expansion_iterations=1,
            text_model="en_core_web_sm",
        )

    def test_expansion_can_trigger(self, pipeline_with_expansion: SCLPipeline) -> None:
        """Expansion can be triggered when confidence is low."""
        # Note: This may or may not trigger depending on input
        result = pipeline_with_expansion.process(text="A dog.")

        # Just verify it doesn't crash
        assert isinstance(result, PipelineResult)


class TestPipelineBatch:
    """Tests for batch processing."""

    @pytest.fixture
    def pipeline(self) -> SCLPipeline:
        """Create a pipeline."""
        return SCLPipeline(enable_expansion=False, text_model="en_core_web_sm")

    def test_batch_processing(self, pipeline: SCLPipeline) -> None:
        """Process multiple inputs in batch."""
        inputs = [
            {"text": "First input."},
            {"text": "Second input."},
        ]

        results = pipeline.process_batch(inputs)

        assert len(results) == 2
        assert all(isinstance(r, PipelineResult) for r in results)

    def test_empty_batch(self, pipeline: SCLPipeline) -> None:
        """Empty batch returns empty results."""
        results = pipeline.process_batch([])
        assert results == []
