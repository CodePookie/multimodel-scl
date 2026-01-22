"""Audio semantic extractor with mock mode for testing.

Extracts events, emotion, and intent from audio.
Includes mock mode for testing cross-modal contradiction detection.
"""

from dataclasses import dataclass, field
from typing import Any

import structlog

from src.core.schema import Entity, Relation
from src.extractors.base import BaseExtractor

logger = structlog.get_logger(__name__)


@dataclass
class MockAudioScenario:
    """A mock audio scenario for testing cross-modal interactions.
    
    Attributes:
        name: Scenario name for logging.
        entities: Mock entities to return.
        relations: Mock relations to return.
        description: Human-readable description of what the audio "contains".
    """
    name: str
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    description: str = ""


# Pre-defined mock scenarios for testing
MOCK_SCENARIOS: dict[str, MockAudioScenario] = {
    "sunny_weather": MockAudioScenario(
        name="sunny_weather",
        description="Audio indicates sunny weather (birds chirping, no rain)",
        entities=[
            Entity(
                id="audio_e0",
                label="sunny",
                type="WEATHER",
                source_modality="audio",
                confidence=0.85,
                attributes={"audio_cue": "birds_chirping", "mock": True},
            ),
        ],
    ),
    "rainy_weather": MockAudioScenario(
        name="rainy_weather", 
        description="Audio indicates rainy weather (rain sounds)",
        entities=[
            Entity(
                id="audio_e0",
                label="raining",
                type="WEATHER",
                source_modality="audio",
                confidence=0.90,
                attributes={"audio_cue": "rain_sounds", "mock": True},
            ),
        ],
    ),
    "dog_barking": MockAudioScenario(
        name="dog_barking",
        description="Audio of a dog barking",
        entities=[
            Entity(
                id="audio_e0",
                label="dog",
                type="ANIMAL",
                source_modality="audio",
                confidence=0.88,
                attributes={"audio_cue": "barking", "mock": True},
            ),
        ],
    ),
    "cat_meowing": MockAudioScenario(
        name="cat_meowing",
        description="Audio of a cat meowing (contradicts 'dog' in text)",
        entities=[
            Entity(
                id="audio_e0",
                label="cat",
                type="ANIMAL",
                source_modality="audio",
                confidence=0.87,
                attributes={"audio_cue": "meowing", "mock": True},
            ),
        ],
    ),
    "office_sounds": MockAudioScenario(
        name="office_sounds",
        description="Office environment sounds (keyboards, chatter)",
        entities=[
            Entity(
                id="audio_e0",
                label="office",
                type="LOCATION",
                source_modality="audio",
                confidence=0.75,
                attributes={"audio_cue": "keyboard_typing", "mock": True},
            ),
        ],
    ),
}


class AudioExtractor(BaseExtractor):
    """Extract semantic elements from audio.

    Supports two modes:
    1. Placeholder mode (default): Returns empty results
    2. Mock mode: Returns predefined scenarios for testing cross-modal logic
    
    Mock mode is useful for testing:
    - Cross-modal agreement (text says "dog", audio has barking)
    - Cross-modal contradiction (text says "sunny", audio has rain sounds)
    - Confidence scoring with multiple modalities

    Example:
        >>> # Placeholder mode
        >>> extractor = AudioExtractor()
        >>> entities, relations = extractor.extract(audio_data)  # Returns empty
        
        >>> # Mock mode for testing contradictions
        >>> extractor = AudioExtractor(mock_scenario="rainy_weather")
        >>> entities, relations = extractor.extract(None)  # Returns rain entity
    """

    def __init__(
        self, 
        model_name: str = "placeholder",
        mock_scenario: str | None = None,
    ) -> None:
        """Initialize the audio extractor.

        Args:
            model_name: Audio model identifier (placeholder for now).
            mock_scenario: Name of mock scenario to use. If None, placeholder mode.
                Available: sunny_weather, rainy_weather, dog_barking, cat_meowing, office_sounds
        """
        super().__init__(modality="audio", model_name=model_name)
        self.mock_scenario = mock_scenario
        self._scenario: MockAudioScenario | None = None
        
        if mock_scenario:
            if mock_scenario in MOCK_SCENARIOS:
                self._scenario = MOCK_SCENARIOS[mock_scenario]
                logger.info(
                    "audio_extractor_mock_mode",
                    scenario=mock_scenario,
                    description=self._scenario.description,
                )
            else:
                logger.warning(
                    "unknown_mock_scenario",
                    scenario=mock_scenario,
                    available=list(MOCK_SCENARIOS.keys()),
                )
        else:
            logger.warning(
                "audio_extractor_placeholder",
                message="AudioExtractor is a placeholder. Use mock_scenario for testing.",
            )

    def extract_entities(self, data: Any) -> list[Entity]:
        """Extract entities from audio.

        In mock mode, returns predefined entities for testing.
        In placeholder mode, returns empty list.

        Args:
            data: Audio data (ignored in mock/placeholder mode).

        Returns:
            List of entities (mock or empty).
        """
        if self._scenario:
            logger.debug(
                "mock_audio_entities",
                scenario=self.mock_scenario,
                count=len(self._scenario.entities),
            )
            # Return copies to avoid mutation
            return [
                Entity(
                    id=e.id,
                    label=e.label,
                    type=e.type,
                    source_modality=e.source_modality,
                    confidence=e.confidence,
                    attributes=e.attributes.copy() if e.attributes else None,
                )
                for e in self._scenario.entities
            ]
        
        logger.debug("audio_entity_extraction_skipped", reason="placeholder")
        return []

    def extract_relations(
        self, data: Any, entities: list[Entity]
    ) -> list[Relation]:
        """Extract relations from audio.

        In mock mode, returns predefined relations for testing.
        In placeholder mode, returns empty list.

        Args:
            data: Audio data (ignored in mock/placeholder mode).
            entities: Previously extracted entities.

        Returns:
            List of relations (mock or empty).
        """
        if self._scenario:
            logger.debug(
                "mock_audio_relations",
                scenario=self.mock_scenario,
                count=len(self._scenario.relations),
            )
            return list(self._scenario.relations)
        
        logger.debug("audio_relation_extraction_skipped", reason="placeholder")
        return []
    
    @classmethod
    def list_mock_scenarios(cls) -> list[str]:
        """List available mock scenarios.
        
        Returns:
            List of scenario names.
        """
        return list(MOCK_SCENARIOS.keys())
    
    @classmethod
    def create_custom_mock(
        cls,
        entities: list[Entity],
        relations: list[Relation] | None = None,
    ) -> "AudioExtractor":
        """Create an AudioExtractor with custom mock entities.
        
        Useful for testing specific contradiction scenarios.
        
        Args:
            entities: Custom entities to return.
            relations: Custom relations to return.
            
        Returns:
            AudioExtractor configured with custom mock data.
        """
        extractor = cls(mock_scenario=None)
        extractor._scenario = MockAudioScenario(
            name="custom",
            entities=entities,
            relations=relations or [],
            description="Custom mock scenario",
        )
        logger.info("audio_extractor_custom_mock", entity_count=len(entities))
        return extractor
