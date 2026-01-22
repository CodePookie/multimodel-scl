"""Pytest fixtures for SCL tests."""

import pytest
import random
import numpy as np


@pytest.fixture(autouse=True)
def set_random_seed() -> None:
    """Set random seed for reproducibility."""
    random.seed(42)
    np.random.seed(42)


@pytest.fixture
def sample_text() -> str:
    """Sample text input for testing."""
    return "John Smith works at Google in New York City."


@pytest.fixture
def sample_text_no_entities() -> str:
    """Text without named entities."""
    return "The quick brown fox jumps over the lazy dog."


@pytest.fixture
def sample_entities() -> list[dict]:
    """Sample entity data."""
    return [
        {
            "id": "e1",
            "label": "dog",
            "type": "object",
            "source_modality": "image",
            "confidence": 0.95,
        },
        {
            "id": "e2",
            "label": "ball",
            "type": "object",
            "source_modality": "image",
            "confidence": 0.88,
        },
        {
            "id": "e3",
            "label": "park",
            "type": "GPE",
            "source_modality": "text",
            "confidence": 0.92,
        },
    ]


@pytest.fixture
def sample_relations() -> list[dict]:
    """Sample relation data."""
    return [
        {
            "source": "e1",
            "target": "e2",
            "type": "spatial",
            "label": "next_to",
            "confidence": 0.85,
        },
    ]
