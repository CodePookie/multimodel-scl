"""Cross-modal contradiction detection experiment.

Tests how the confidence scorer reacts when audio mock contradicts text.
Example: Text says "sunny day", audio mock returns "rainy weather".
"""

import argparse
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import structlog

from src.core.merger import SemanticMerger
from src.core.schema import Entity
from src.confidence.scorer import ConfidenceScorer
from src.confidence.gate import ConfidenceGate
from src.extractors.text_extractor import TextExtractor, preload_model
from src.extractors.audio_extractor import AudioExtractor, MOCK_SCENARIOS

logger = structlog.get_logger(__name__)


@dataclass
class ContradictionResult:
    """Result of contradiction experiment.
    
    Attributes:
        scenario: Name of the test scenario.
        text_input: Text that was processed.
        audio_scenario: Mock audio scenario used.
        text_entities: Number of text entities.
        audio_entities: Number of audio entities.
        confidence_text_only: Confidence with text only.
        confidence_multimodal: Confidence with text + audio.
        confidence_delta: Change in confidence.
        contradiction_detected: Whether contradiction was flagged.
        should_expand: Whether expansion was triggered.
    """
    scenario: str
    text_input: str
    audio_scenario: str
    text_entities: int
    audio_entities: int
    confidence_text_only: float
    confidence_multimodal: float
    confidence_delta: float
    contradiction_detected: bool
    should_expand: bool


def run_contradiction_test(
    text: str,
    audio_scenario: str,
    threshold: float = 0.7,
) -> ContradictionResult:
    """Test cross-modal contradiction detection.
    
    Args:
        text: Input text.
        audio_scenario: Mock audio scenario name.
        threshold: Confidence threshold.
        
    Returns:
        ContradictionResult with analysis.
    """
    # Initialize components
    text_extractor = TextExtractor()
    audio_extractor = AudioExtractor(mock_scenario=audio_scenario)
    merger = SemanticMerger()
    scorer = ConfidenceScorer()
    gate = ConfidenceGate(threshold=threshold)
    
    # Extract from text
    text_entities, text_relations = text_extractor.extract(text)
    
    # Extract from audio (mock)
    audio_entities, audio_relations = audio_extractor.extract(None)
    
    # Score text only
    text_core = merger.merge([(text_entities, text_relations)])
    confidence_text_only = scorer.compute(text_core)
    
    # Score multimodal (text + audio)
    multimodal_core = merger.merge([
        (text_entities, text_relations),
        (audio_entities, audio_relations),
    ])
    confidence_multimodal = scorer.compute(multimodal_core)
    
    # Check gate decision (expects list of modalities, not confidence)
    decision = gate.evaluate(multimodal_core, expected_modalities=["text", "audio"])
    
    # Determine if contradiction was detected
    confidence_delta = confidence_multimodal - confidence_text_only
    contradiction_detected = confidence_delta < -0.05  # Significant drop
    
    scenario_name = f"text_vs_{audio_scenario}"
    
    return ContradictionResult(
        scenario=scenario_name,
        text_input=text,
        audio_scenario=audio_scenario,
        text_entities=len(text_entities),
        audio_entities=len(audio_entities),
        confidence_text_only=confidence_text_only,
        confidence_multimodal=confidence_multimodal,
        confidence_delta=confidence_delta,
        contradiction_detected=contradiction_detected,
        should_expand=decision.should_expand,
    )


# Predefined test cases: (text, audio_scenario, expected_contradiction)
TEST_CASES = [
    # Agreement scenarios (should NOT detect contradiction)
    ("A dog is barking in the park.", "dog_barking", False),
    ("It's a rainy day in Seattle.", "rainy_weather", False),
    
    # Contradiction scenarios (should detect contradiction)  
    ("It's a sunny day at the beach.", "rainy_weather", True),
    ("A dog is playing in the yard.", "cat_meowing", True),
    ("We're at a quiet park.", "office_sounds", True),
]


def run_all_contradiction_tests(threshold: float = 0.7) -> list[ContradictionResult]:
    """Run all predefined contradiction tests.
    
    Args:
        threshold: Confidence threshold.
        
    Returns:
        List of ContradictionResult.
    """
    results = []
    
    for text, audio_scenario, _ in TEST_CASES:
        logger.info(
            "running_contradiction_test",
            text=text[:50],
            audio=audio_scenario,
        )
        result = run_contradiction_test(text, audio_scenario, threshold)
        results.append(result)
        
        logger.info(
            "contradiction_test_complete",
            scenario=result.scenario,
            delta=f"{result.confidence_delta:+.3f}",
            detected=result.contradiction_detected,
        )
    
    return results


def format_results_table(results: list[ContradictionResult]) -> str:
    """Format results as a readable table."""
    lines = [
        "",
        "=" * 100,
        "CROSS-MODAL CONTRADICTION DETECTION EXPERIMENT",
        "=" * 100,
        f"{'Scenario':<30} {'Text Conf':<12} {'Multi Conf':<12} {'Delta':<10} {'Detected?':<10}",
        "-" * 100,
    ]
    
    for r in results:
        detected_str = "✓ YES" if r.contradiction_detected else "✗ NO"
        lines.append(
            f"{r.scenario:<30} {r.confidence_text_only:<12.3f} "
            f"{r.confidence_multimodal:<12.3f} {r.confidence_delta:<+10.3f} {detected_str:<10}"
        )
    
    lines.append("-" * 100)
    
    # Summary
    detected_count = sum(1 for r in results if r.contradiction_detected)
    lines.append(f"\nContradictions detected: {detected_count}/{len(results)}")
    
    lines.append("=" * 100)
    return "\n".join(lines)


def main() -> None:
    """CLI entry point for contradiction experiment."""
    parser = argparse.ArgumentParser(description="Cross-Modal Contradiction Detection")
    parser.add_argument("--text", type=str, help="Custom text input")
    parser.add_argument("--audio", type=str, choices=list(MOCK_SCENARIOS.keys()),
                        help="Audio mock scenario")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--output", type=str, help="Output JSON file")
    parser.add_argument("--all", action="store_true", help="Run all predefined tests")
    args = parser.parse_args()
    
    # Preload model
    preload_model()
    
    if args.all or (not args.text and not args.audio):
        # Run all tests
        logger.info("running_all_contradiction_tests")
        results = run_all_contradiction_tests(args.threshold)
        print(format_results_table(results))
        
        output = {
            "experiment": "cross_modal_contradiction",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "threshold": args.threshold,
            "test_count": len(results),
            "contradictions_detected": sum(1 for r in results if r.contradiction_detected),
            "results": [asdict(r) for r in results],
        }
    else:
        # Run single test
        if not args.text or not args.audio:
            parser.error("--text and --audio are required for single test mode")
        
        result = run_contradiction_test(args.text, args.audio, args.threshold)
        print(f"\nScenario: {result.scenario}")
        print(f"Text confidence: {result.confidence_text_only:.3f}")
        print(f"Multimodal confidence: {result.confidence_multimodal:.3f}")
        print(f"Delta: {result.confidence_delta:+.3f}")
        print(f"Contradiction detected: {result.contradiction_detected}")
        
        output = {
            "experiment": "cross_modal_contradiction_single",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "result": asdict(result),
        }
    
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        logger.info("results_saved", path=args.output)


if __name__ == "__main__":
    main()
