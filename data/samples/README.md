# Sample Data for SCL Testing

This directory contains sample data for testing all SCL modalities.

## Directory Structure

```
samples/
├── text/           # Text documents for NER extraction
├── images/         # Images for object detection (YOLO)
├── audio/          # Audio files (mock scenarios for now)
├── video/          # Video files (frame extraction)
└── multimodal/     # Combined scenarios for cross-modal testing
```

## Generating Sample Data

Run the sample generator to create test data:

```bash
python -m data.generate_samples
```

## Sample Scenarios

1. **Office Scene**: Person at desk with laptop, coffee mug
2. **Park Scene**: Dog playing with ball, trees, sunny weather
3. **Street Scene**: Cars, pedestrians, traffic signs
4. **Kitchen Scene**: Food items, appliances, person cooking
5. **Beach Scene**: Ocean, people, umbrella, sunny weather
