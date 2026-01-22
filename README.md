# 🧠 Semantic Compression Layer (SCL)

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-54%20passed-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **A meaning-first approach to multimodal AI** — Extract semantics before fusion, enabling efficient reasoning with interpretable, compressed representations.

---

## 📋 Abstract

Traditional multimodal AI systems encode all modalities (text, image, audio, video) at full resolution, then align dense embeddings in a shared latent space. This approach is:
- **Computationally expensive** — Processing 768+ dimensional vectors per token
- **Memory intensive** — Storing massive embedding matrices
- **Opaque** — No interpretable intermediate representations

**Semantic Compression Layer (SCL)** takes a fundamentally different approach:

```
Raw Multimodal Data
    ↓
Modality-Specific Semantic Extractors (NER, Object Detection, Audio Events)
    ↓
Unified Semantic Core (JSON/Graph — Human Readable)
    ↓
Confidence Scoring + Consistency Checks
    ↓
Confidence-Gated Progressive Expansion (Only when needed)
    ↓
LLM / RAG / Reasoning Layer
```

**Core Insight:** Most reasoning tasks don't need pixel-level image data or full audio waveforms. They need *meaning* — entities, relations, events, and their confidence scores.

---

## 🏗️ Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          SEMANTIC COMPRESSION LAYER                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │    TEXT      │  │    IMAGE     │  │    AUDIO     │  │    VIDEO     │    │
│  │  (spaCy NER) │  │   (YOLOv8)   │  │   (Mock/TBD) │  │  (Frames→)   │    │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘    │
│         │                 │                 │                 │             │
│         ▼                 ▼                 ▼                 ▼             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                     SEMANTIC MERGER                                  │   │
│  │  • Entity deduplication    • Relation remapping                      │   │
│  │  • Cross-modal linking     • Modality tagging                        │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                     SEMANTIC CORE (JSON/Graph)                       │   │
│  │  {entities: [...], relations: [...], meta: {...}}                    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                     CONFIDENCE SCORER                                │   │
│  │  C = w₁·Cᵢₙₜᵣₐ + w₂·Cₓ + w₃·Cₖ - w₄·Cᵤ                             │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                          ┌─────────┴─────────┐                              │
│                          ▼                   ▼                              │
│                   C ≥ threshold        C < threshold                        │
│                          │                   │                              │
│                          ▼                   ▼                              │
│                   ┌──────────┐      ┌─────────────────┐                    │
│                   │  OUTPUT  │      │   PROGRESSIVE   │                    │
│                   │  (Done)  │      │   EXPANSION     │                    │
│                   └──────────┘      └─────────────────┘                    │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Key Components

| Component | File | Purpose |
|-----------|------|---------|
| **TextExtractor** | `src/extractors/text_extractor.py` | NER + noun chunks via spaCy |
| **ImageExtractor** | `src/extractors/image_extractor.py` | Object detection via YOLOv8 |
| **AudioExtractor** | `src/extractors/audio_extractor.py` | Mock mode for testing (full impl TBD) |
| **SemanticMerger** | `src/core/merger.py` | Cross-modal entity fusion |
| **SemanticGraph** | `src/core/graph.py` | NetworkX graph operations |
| **ConfidenceScorer** | `src/confidence/scorer.py` | Mathematical confidence computation |
| **ConfidenceGate** | `src/confidence/gate.py` | Expansion trigger logic |
| **ProgressiveExpander** | `src/expansion/expander.py` | Selective modality re-processing |
| **SCLPipeline** | `src/pipeline.py` | End-to-end orchestration |

---

## 🔬 Mathematical Formulation

### Confidence Scoring Formula

The overall confidence score is computed as:

$$C = w_1 \cdot C_{intra} + w_2 \cdot C_{cross} + w_3 \cdot C_{complete} - w_4 \cdot C_{contradict}$$

Where:
- **C_intra** — Average confidence of extracted entities within each modality
- **C_cross** — Cross-modal agreement (entity overlap between modalities)
- **C_complete** — Completeness score (entities + relations coverage)
- **C_contradict** — Contradiction penalty (conflicting entities across modalities)

**Default Weights:**
```python
w₁ = 0.35  # Intra-modal confidence weight
w₂ = 0.30  # Cross-modal agreement weight
w₃ = 0.25  # Completeness weight
w₄ = 0.10  # Contradiction penalty weight
```

### Confidence Gate Decision

```python
if confidence >= threshold:  # Default τ = 0.7
    return semantic_core  # Done — sufficient confidence
else:
    trigger_expansion(failing_modalities)  # Re-process weak modalities
```

### Cross-Modal Agreement Formula

$$C_{cross} = \frac{|E_{text} \cap E_{image} \cap E_{audio}|}{|E_{text} \cup E_{image} \cup E_{audio}|}$$

Measures Jaccard similarity of entity labels across modalities.

### Completeness Score

$$C_{complete} = \alpha \cdot \frac{\min(|E|, E_{max})}{E_{max}} + \beta \cdot \frac{\min(|R|, R_{max})}{R_{max}}$$

Where α = 0.6, β = 0.4, E_max = 10, R_max = 5 (configurable).

---

## 📥 Sample Input / Output

### Input

```python
from src.pipeline import SCLPipeline

pipeline = SCLPipeline(confidence_threshold=0.7)
result = pipeline.process(
    text="John Smith works at Google in New York City. A dog was playing with a ball.",
    image="path/to/office_scene.jpg",  # Optional
    audio=None,  # Optional
)
```

### Output — Semantic Core (JSON)

```json
{
  "id": "a1b2c3d4",
  "timestamp": "2026-01-22T21:30:00",
  "entities": [
    {
      "id": "text_e0",
      "label": "John Smith",
      "type": "PERSON",
      "source_modality": "text",
      "confidence": 0.92,
      "attributes": {
        "start_char": 0,
        "end_char": 10,
        "extraction_method": "ner"
      }
    },
    {
      "id": "text_e1",
      "label": "Google",
      "type": "ORG",
      "source_modality": "text",
      "confidence": 0.90,
      "attributes": {"extraction_method": "ner"}
    },
    {
      "id": "text_e2",
      "label": "New York City",
      "type": "GPE",
      "source_modality": "text",
      "confidence": 0.94,
      "attributes": {"extraction_method": "ner"}
    },
    {
      "id": "text_e3",
      "label": "dog",
      "type": "OBJECT",
      "source_modality": "text",
      "confidence": 0.75,
      "attributes": {"extraction_method": "noun_chunk"}
    },
    {
      "id": "text_e4",
      "label": "ball",
      "type": "OBJECT",
      "source_modality": "text",
      "confidence": 0.75,
      "attributes": {"extraction_method": "noun_chunk"}
    }
  ],
  "relations": [
    {
      "source": "text_e0",
      "target": "text_e1",
      "type": "semantic",
      "label": "work_at",
      "confidence": 0.75
    },
    {
      "source": "text_e3",
      "target": "text_e4",
      "type": "semantic",
      "label": "play_with",
      "confidence": 0.75
    }
  ],
  "meta": {
    "modalities_present": ["text"],
    "expansion_triggered": false,
    "processing_latency_ms": 67.5,
    "token_count": 907
  }
}
```

### Pipeline Result Object

```python
print(f"Confidence: {result.confidence}")        # 0.752
print(f"Entities: {len(result.core.entities)}")  # 5
print(f"Relations: {len(result.core.relations)}")# 2
print(f"Latency: {result.latency_ms:.1f}ms")     # 67.5ms
print(f"Tokens: {result.token_count}")           # 907
print(f"Expansion: {result.expansion_triggered}")# False
```

---

## 🎥 Multimodal Processing

### Text Processing

```python
from src.extractors.text_extractor import TextExtractor

extractor = TextExtractor(model_name="en_core_web_lg")  # or en_core_web_trf
entities, relations = extractor.extract("John works at Google in NYC.")

# Extracts:
# - Named Entities: PERSON, ORG, GPE, DATE, MONEY, etc.
# - Noun Chunks: Common nouns as OBJECT type
# - Relations: Subject-Verb-Object patterns
```

### Image Processing

```python
from src.extractors.image_extractor import ImageExtractor

extractor = ImageExtractor(model_name="yolov8n.pt")
entities, relations = extractor.extract("path/to/image.jpg")

# Extracts:
# - Objects: person, dog, car, etc. with bounding boxes
# - Spatial Relations: left_of, right_of, above, below, overlaps
# - Confidence: YOLO detection confidence
```

### Audio Processing (Mock Mode for Testing)

```python
from src.extractors.audio_extractor import AudioExtractor

# Production placeholder
extractor = AudioExtractor()  # Returns empty (placeholder)

# Testing mode — simulate cross-modal scenarios
extractor = AudioExtractor(mock_scenario="dog_barking")
entities, relations = extractor.extract(None)

# Available mock scenarios:
# - sunny_weather, rainy_weather
# - dog_barking, cat_meowing  
# - office_sounds
```

### Video Processing

Videos are processed as sequences of image frames:

```python
# Conceptual (frame-by-frame processing)
from src.extractors.image_extractor import ImageExtractor
import cv2

extractor = ImageExtractor()
video = cv2.VideoCapture("path/to/video.mp4")

all_entities = []
while True:
    ret, frame = video.read()
    if not ret:
        break
    entities, relations = extractor.extract(frame)
    all_entities.extend(entities)
    # Temporal linking between frames (future work)
```

---

## 🆕 What's New vs. Traditional Approaches

| Aspect | Traditional (CLIP/Embedding) | SCL (This Project) |
|--------|------------------------------|-------------------|
| **Representation** | Dense 768-dim vectors | Sparse JSON/Graph |
| **Interpretability** | Opaque latent space | Human-readable entities |
| **Storage** | ~6KB per embedding | ~0.4KB per semantic core |
| **Missing Modalities** | Graceful degradation hard | Built-in confidence gating |
| **Contradiction Detection** | Not explicit | Mathematical formula |
| **Processing** | All-at-once | Progressive expansion |
| **Token Efficiency** | High token count | **85% reduction** |

### Key Innovations

1. **Noun Chunk Extraction** — Beyond NER to capture common nouns ("dog", "ball")
2. **Confidence-Gated Expansion** — Only re-process failing modalities
3. **Cross-Modal Agreement Scoring** — Jaccard similarity across modalities
4. **Mock Audio Layer** — Test contradiction detection without real audio
5. **Model Caching** — Module-level cache prevents redundant model loading

---

## 📊 Benchmark Results (January 2026)

### Model Performance Comparison

| Model | Load Time | Process Time | Entities | Confidence | Speedup |
|-------|-----------|--------------|----------|------------|---------|
| `en_core_web_lg` | 822ms | **11.1ms** | 9 | 0.724 | **5.3x** ✓ |
| `en_core_web_md` | 2822ms | 12.0ms | 9 | 0.724 | 4.9x |
| `en_core_web_trf` | 1208ms | 59.1ms | 9 | 0.724 | 1.0x |

**🏆 Recommendation:** Use `en_core_web_lg` for production — **5.3x faster** than transformer with identical accuracy.

### Efficiency Metrics

| Metric | Value |
|--------|-------|
| Processing Latency | **67.5ms** (cached model) |
| Token Count | **907 tokens** (vs. ~6000 for embeddings) |
| Storage Footprint | **0.4 KB** per semantic core |
| Memory Usage | 1.5 GB (spaCy transformer model) |
| Confidence Score | **0.752** (above 0.7 threshold) |

### Ablation Study Results

| Variant | Latency | Confidence | Notes |
|---------|---------|------------|-------|
| Full SCL Pipeline | 91ms | 0.752 | Complete with gating |
| No Confidence Gate | 79ms | N/A | Saves 12ms, loses detection |
| No Expansion | 90ms | 0.752 | No recovery mechanism |

### Cross-Modal Contradiction Detection

| Scenario | Text Conf | Multimodal Conf | Delta | Detected |
|----------|-----------|-----------------|-------|----------|
| sunny_text + rainy_audio | 0.725 | 0.439 | **-0.286** | ✓ |
| dog_text + cat_audio | 0.687 | 0.409 | **-0.277** | ✓ |

---

## 📁 File Structure

```
scl/
├── src/
│   ├── __init__.py
│   ├── pipeline.py                 # End-to-end SCL pipeline
│   ├── extractors/
│   │   ├── __init__.py
│   │   ├── base.py                 # Abstract BaseExtractor
│   │   ├── text_extractor.py       # spaCy NER + noun chunks
│   │   ├── image_extractor.py      # YOLOv8 object detection
│   │   └── audio_extractor.py      # Mock mode + placeholder
│   ├── core/
│   │   ├── __init__.py
│   │   ├── schema.py               # Pydantic models (Entity, Relation, SemanticCore)
│   │   ├── merger.py               # Cross-modal semantic fusion
│   │   └── graph.py                # NetworkX graph abstraction
│   ├── confidence/
│   │   ├── __init__.py
│   │   ├── scorer.py               # Confidence computation
│   │   └── gate.py                 # Expansion trigger logic
│   └── expansion/
│       ├── __init__.py
│       └── expander.py             # Progressive expansion
├── baselines/
│   ├── clip_baseline.py            # CLIP embedding baseline
│   └── embedding_only.py           # Dense embedding approach
├── benchmarks/
│   ├── run_efficiency.py           # Latency, memory, tokens
│   ├── run_robustness.py           # Missing modality handling
│   ├── run_interpretability.py     # Explanation quality
│   └── run_model_comparison.py     # spaCy model tradeoffs
├── experiments/
│   ├── ablation_no_gate.py         # Without confidence gate
│   ├── ablation_no_expansion.py    # Without progressive expansion
│   ├── contradiction_detection.py  # Cross-modal contradiction tests
│   └── run_all.py                  # Full experiment suite
├── tests/
│   ├── test_extractors.py          # Extractor unit tests
│   ├── test_core.py                # Schema/merger/graph tests
│   ├── test_confidence.py          # Scorer/gate tests
│   └── test_pipeline.py            # Integration tests
├── logs/                           # Experiment outputs (gitignored)
├── data/                           # Dataset storage (gitignored)
├── conftest.py                     # Pytest fixtures
├── pyproject.toml                  # Dependencies & config
├── requirements.txt                # Pip compatibility
└── README.md                       # This file
```

---

## 🔧 Installation

### Prerequisites

- Python 3.12+
- 4GB RAM minimum (8GB recommended for transformer models)
- Git

### Quick Install

```bash
# Clone repository
git clone https://github.com/your-org/scl.git
cd scl

# Create virtual environment
python -m venv .venv

# Activate environment
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Install package with dev dependencies
pip install -e ".[dev]"

# Download spaCy models
python -m spacy download en_core_web_lg    # Recommended (balanced)
python -m spacy download en_core_web_trf   # Best accuracy (slower)
```

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `spacy` | ^3.7 | NLP pipeline |
| `ultralytics` | ^8.0 | YOLOv8 object detection |
| `networkx` | ^3.0 | Graph operations |
| `pydantic` | ^2.0 | Data validation |
| `structlog` | ^24.0 | Structured logging |
| `tiktoken` | ^0.5 | Token counting |
| `numpy` | ^2.0 | Numerical operations |
| `pillow` | ^11.0 | Image processing |

**Dev Dependencies:**
| Package | Version | Purpose |
|---------|---------|---------|
| `pytest` | ^9.0 | Testing |
| `pytest-cov` | ^7.0 | Coverage |
| `sentence-transformers` | ^5.0 | Interpretability benchmarks |
| `ruff` | ^0.9 | Linting |
| `mypy` | ^1.0 | Type checking |

---

## 🚀 Usage

### Basic Usage

```python
from src.pipeline import SCLPipeline

# Initialize with default settings
pipeline = SCLPipeline()

# Process text
result = pipeline.process(text="Apple announced new products in Cupertino.")

# Access results
print(result.core.to_json())
print(f"Confidence: {result.confidence:.2%}")
```

### Custom Configuration

```python
pipeline = SCLPipeline(
    confidence_threshold=0.75,      # Higher threshold
    enable_expansion=True,          # Allow progressive expansion
    max_expansion_iterations=3,     # Max retries per modality
)
```

### Using Different spaCy Models

```python
from src.extractors.text_extractor import TextExtractor, SpacyModel, preload_model

# Preload model at startup (avoid cold-start latency)
preload_model(SpacyModel.LG.value)

# Use specific model
extractor = TextExtractor(model_name="en_core_web_lg")
```

### Testing Cross-Modal Contradictions

```python
from src.extractors.audio_extractor import AudioExtractor

# Simulate rainy audio contradicting sunny text
audio_extractor = AudioExtractor(mock_scenario="rainy_weather")
audio_entities, _ = audio_extractor.extract(None)

# Merge with text and observe confidence drop
```

### CLI Usage

```bash
# Run pipeline from command line
python -m src.pipeline --text "John works at Google." --threshold 0.7

# Run benchmarks
python -m benchmarks.run_efficiency --output logs/efficiency.json
python -m benchmarks.run_model_comparison --models md lg trf

# Run experiments
python -m experiments.run_all --dataset coco --seed 42
python -m experiments.contradiction_detection --all

# Run tests
pytest tests/ -v --cov=src
```

---

## 🧪 Running Tests

```bash
# Full test suite
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=src --cov-report=term-missing

# Specific test file
pytest tests/test_extractors.py -v

# Run tests matching pattern
pytest tests/ -k "confidence" -v
```

**Current Status:** ✅ 54/54 tests passing

---

## 📈 Experiments & Ablations

### Run All Experiments

```bash
python -m experiments.run_all --dataset coco --seed 42
```

### Individual Ablations

```bash
# Test: Does confidence gate help?
python -m experiments.ablation_no_gate --seed 42

# Test: Does progressive expansion help?
python -m experiments.ablation_no_expansion --seed 42

# Test: Cross-modal contradiction detection
python -m experiments.contradiction_detection --all
```

---

## 🔑 Key Code Highlights

### Confidence Scoring (`src/confidence/scorer.py`)

```python
def compute(self, core: SemanticCore) -> float:
    """Compute overall confidence score."""
    intra = self._compute_intra_modal_confidence(core)
    cross = self._compute_cross_modal_agreement(core)
    complete = self._compute_completeness(core)
    contradict = self._detect_contradictions(core)

    confidence = (
        self.intra_weight * intra
        + self.cross_weight * cross
        + self.completeness_weight * complete
        - self.contradiction_weight * contradict
    )

    return max(0.0, min(1.0, confidence))
```

### Noun Chunk Extraction (`src/extractors/text_extractor.py`)

```python
# Extract noun chunks as OBJECT type (beyond traditional NER)
for chunk in doc.noun_chunks:
    if chunk.root.pos_ in {"NOUN", "PROPN"}:
        entity = Entity(
            label=chunk.root.text,
            type="OBJECT",
            source_modality="text",
            confidence=0.75,
        )
```

### Module-Level Model Caching

```python
_MODEL_CACHE: dict[str, Any] = {}

def preload_model(model_name: str) -> None:
    """Preload model to avoid cold-start latency."""
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = spacy.load(model_name)
```

### Cross-Modal Agreement Detection

```python
def _compute_cross_modal_agreement(self, core: SemanticCore) -> float:
    """Compute Jaccard similarity of entities across modalities."""
    modalities = set(e.source_modality for e in core.entities)
    if len(modalities) <= 1:
        return 1.0  # Single modality = perfect agreement
    
    label_sets = {
        m: {e.label.lower() for e in core.entities if e.source_modality == m}
        for m in modalities
    }
    
    intersection = set.intersection(*label_sets.values())
    union = set.union(*label_sets.values())
    
    return len(intersection) / len(union) if union else 0.0
```

---

## 🎯 Production Checklist

- [x] All 54 tests passing
- [x] Confidence scoring validated
- [x] Cross-modal contradiction detection working
- [x] Model caching implemented
- [x] Structured logging (structlog)
- [x] Pydantic V2 compliant
- [x] CLI interface
- [x] Multiple spaCy model support
- [x] Benchmark suite
- [x] Ablation studies
- [ ] GPU acceleration (optional)
- [ ] Real audio extractor implementation
- [ ] Video frame processing with temporal linking
- [ ] Docker containerization
- [ ] FastAPI endpoint
- [ ] Kubernetes deployment

---

## 📚 Research Context

This project implements concepts from:

- **Semantic Compression** — Reducing information to meaning-bearing symbols
- **Multimodal Fusion** — Combining modalities at semantic level rather than embedding level
- **Confidence-Gated Processing** — Selective computation based on uncertainty
- **Progressive Disclosure** — Expanding detail only when needed
- **Interpretable AI** — Human-readable intermediate representations

### Related Work

| Approach | Comparison to SCL |
|----------|------------------|
| CLIP | Embedding alignment; SCL uses semantic extraction |
| BLIP-2 | End-to-end VLM; SCL is modular and interpretable |
| Flamingo | Frozen LLM + vision; SCL compresses before LLM |
| LLaVA | Fine-tuned multimodal; SCL is training-free |

---

## 🛠️ Troubleshooting

### Common Issues

**1. spaCy model not found**
```bash
python -m spacy download en_core_web_lg
```

**2. High latency on first run**
```python
# Preload model at startup
from src.extractors.text_extractor import preload_model
preload_model("en_core_web_lg")
```

**3. Memory usage too high**
```python
# Use smaller model
extractor = TextExtractor(model_name="en_core_web_md")
```

**4. Pydantic validation errors**
```bash
# Ensure Pydantic V2
pip install pydantic>=2.0
```

---

## 📄 License

MIT License — See [LICENSE](LICENSE) for details.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Run tests (`pytest tests/ -v`)
4. Commit changes (`git commit -m 'Add amazing feature'`)
5. Push to branch (`git push origin feature/amazing-feature`)
6. Open a Pull Request

---

## 📧 Contact

For questions about this M.Tech project, please open an issue or contact the maintainers.

---

<p align="center">
  <b>Build slowly. Measure ruthlessly. Let meaning do the work.</b>
</p>
