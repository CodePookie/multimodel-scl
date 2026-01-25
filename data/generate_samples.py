"""Generate sample data for SCL multimodal testing.

Creates synthetic images with known objects for testing the full pipeline.
Uses PIL to generate images with shapes representing objects (since we need
real image files for YOLO, not just descriptions).

Usage:
    python -m data.generate_samples
"""

import json
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Sample data directory
SAMPLES_DIR = Path(__file__).parent / "samples"


def create_directories() -> None:
    """Create sample data directories."""
    dirs = ["text", "images", "audio", "video", "multimodal"]
    for d in dirs:
        (SAMPLES_DIR / d).mkdir(parents=True, exist_ok=True)
    print(f"✓ Created directories in {SAMPLES_DIR}")


def create_text_samples() -> list[dict]:
    """Create sample text documents with rich entity content."""
    samples = [
        {
            "id": "text_001",
            "name": "tech_announcement",
            "content": """Apple Inc. announced a groundbreaking partnership with Microsoft Corporation 
during the Consumer Electronics Show in Las Vegas on January 15, 2026. 
CEO Tim Cook revealed that the companies will collaborate on a $5 billion 
artificial intelligence research initiative. The partnership includes 
Google, Amazon, and Meta as secondary partners. The announcement caused 
Apple's stock to rise by 8% to $245.50 per share.""",
            "expected_entities": ["Apple Inc.", "Microsoft Corporation", "Consumer Electronics Show", 
                                  "Las Vegas", "January 15, 2026", "Tim Cook", "$5 billion",
                                  "Google", "Amazon", "Meta", "8%", "$245.50"],
            "scenario": "corporate_announcement"
        },
        {
            "id": "text_002", 
            "name": "park_scene",
            "content": """A golden retriever named Max was playing fetch with a red ball in Central Park 
on a sunny afternoon. The dog ran across the green grass, jumping over a small 
wooden bench. Nearby, a family was having a picnic under a large oak tree. 
Children were flying colorful kites while their parents watched from a blanket.""",
            "expected_entities": ["golden retriever", "Max", "red ball", "Central Park",
                                  "green grass", "wooden bench", "oak tree", "kites"],
            "scenario": "outdoor_scene"
        },
        {
            "id": "text_003",
            "name": "weather_report",
            "content": """The National Weather Service issued a severe thunderstorm warning for 
New York City and surrounding areas. Heavy rain and winds up to 60 mph are 
expected throughout the evening. Temperatures will drop from 75°F to 55°F 
by midnight. Residents are advised to stay indoors and avoid travel.""",
            "expected_entities": ["National Weather Service", "New York City", 
                                  "60 mph", "75°F", "55°F", "midnight"],
            "scenario": "weather_warning"
        },
        {
            "id": "text_004",
            "name": "kitchen_recipe",
            "content": """Chef Maria prepared a delicious pasta dish in her restaurant kitchen. 
She boiled spaghetti in a large stainless steel pot while sautéing garlic 
and tomatoes in olive oil. The chef added fresh basil, parmesan cheese, 
and a pinch of salt. The dish was served on a white ceramic plate.""",
            "expected_entities": ["Chef Maria", "pasta", "spaghetti", "pot", 
                                  "garlic", "tomatoes", "olive oil", "basil", 
                                  "parmesan cheese", "plate"],
            "scenario": "cooking_scene"
        },
        {
            "id": "text_005",
            "name": "street_scene",
            "content": """A busy intersection in downtown Manhattan showed heavy traffic during 
rush hour. Yellow taxi cabs lined up at the red traffic light while 
pedestrians crossed the zebra crossing. A police officer directed traffic 
near the construction site. Tall skyscrapers lined both sides of 5th Avenue.""",
            "expected_entities": ["Manhattan", "taxi cabs", "traffic light", 
                                  "pedestrians", "police officer", "construction site",
                                  "skyscrapers", "5th Avenue"],
            "scenario": "urban_traffic"
        },
    ]
    
    # Write text files
    for sample in samples:
        filepath = SAMPLES_DIR / "text" / f"{sample['name']}.txt"
        filepath.write_text(sample["content"])
        
        # Write metadata
        meta_path = SAMPLES_DIR / "text" / f"{sample['name']}_meta.json"
        meta_path.write_text(json.dumps({
            "id": sample["id"],
            "name": sample["name"],
            "expected_entities": sample["expected_entities"],
            "scenario": sample["scenario"],
            "created_at": datetime.now().isoformat()
        }, indent=2))
    
    print(f"✓ Created {len(samples)} text samples")
    return samples


def create_simple_image(
    filename: str,
    objects: list[dict],
    size: tuple[int, int] = (640, 480),
    background_color: tuple[int, int, int] = (135, 206, 235),  # Sky blue
) -> Path:
    """Create a simple image with colored shapes representing objects.
    
    Args:
        filename: Output filename
        objects: List of objects with shape, color, position, label
        size: Image dimensions
        background_color: RGB background color
        
    Returns:
        Path to created image
    """
    img = Image.new("RGB", size, background_color)
    draw = ImageDraw.Draw(img)
    
    for obj in objects:
        shape = obj.get("shape", "rectangle")
        color = obj.get("color", (255, 0, 0))
        bbox = obj.get("bbox", (100, 100, 200, 200))  # x1, y1, x2, y2
        label = obj.get("label", "object")
        
        if shape == "rectangle":
            draw.rectangle(bbox, fill=color, outline=(0, 0, 0), width=2)
        elif shape == "ellipse":
            draw.ellipse(bbox, fill=color, outline=(0, 0, 0), width=2)
        elif shape == "polygon":
            # Triangle
            x1, y1, x2, y2 = bbox
            cx = (x1 + x2) // 2
            draw.polygon([(cx, y1), (x1, y2), (x2, y2)], fill=color, outline=(0, 0, 0))
        
        # Add label
        try:
            font = ImageFont.truetype("arial.ttf", 12)
        except OSError:
            font = ImageFont.load_default()
        draw.text((bbox[0], bbox[1] - 15), label, fill=(0, 0, 0), font=font)
    
    filepath = SAMPLES_DIR / "images" / filename
    img.save(filepath)
    return filepath


def create_image_samples() -> list[dict]:
    """Create sample images with known objects for YOLO testing.
    
    Note: YOLO expects real images with actual objects. These synthetic
    images with shapes won't be detected by YOLO, but they test the
    pipeline end-to-end. For real testing, use actual photos.
    """
    samples = []
    
    # Sample 1: Office scene (shapes representing desk items)
    office_objects = [
        {"shape": "rectangle", "color": (139, 90, 43), "bbox": (50, 300, 590, 450), "label": "desk"},
        {"shape": "rectangle", "color": (50, 50, 50), "bbox": (200, 200, 400, 300), "label": "monitor"},
        {"shape": "rectangle", "color": (200, 200, 200), "bbox": (150, 320, 450, 380), "label": "keyboard"},
        {"shape": "ellipse", "color": (255, 255, 255), "bbox": (500, 280, 570, 350), "label": "mug"},
        {"shape": "ellipse", "color": (255, 200, 150), "bbox": (280, 50, 360, 180), "label": "person_head"},
    ]
    create_simple_image("office_scene.jpg", office_objects, background_color=(240, 240, 240))
    samples.append({
        "id": "img_001",
        "name": "office_scene",
        "file": "office_scene.jpg",
        "expected_objects": ["desk", "monitor", "keyboard", "mug", "person"],
        "scenario": "indoor_office"
    })
    
    # Sample 2: Park scene (dog, ball, bench, tree)
    park_objects = [
        {"shape": "rectangle", "color": (34, 139, 34), "bbox": (0, 350, 640, 480), "label": "grass"},
        {"shape": "ellipse", "color": (139, 90, 43), "bbox": (100, 250, 200, 350), "label": "dog"},
        {"shape": "ellipse", "color": (255, 0, 0), "bbox": (250, 320, 290, 360), "label": "ball"},
        {"shape": "rectangle", "color": (139, 69, 19), "bbox": (400, 300, 600, 370), "label": "bench"},
        {"shape": "polygon", "color": (0, 100, 0), "bbox": (500, 50, 620, 280), "label": "tree"},
    ]
    create_simple_image("park_scene.jpg", park_objects)
    samples.append({
        "id": "img_002",
        "name": "park_scene",
        "file": "park_scene.jpg",
        "expected_objects": ["dog", "ball", "bench", "tree"],
        "scenario": "outdoor_park"
    })
    
    # Sample 3: Street scene (cars, people, traffic light)
    street_objects = [
        {"shape": "rectangle", "color": (100, 100, 100), "bbox": (0, 350, 640, 480), "label": "road"},
        {"shape": "rectangle", "color": (255, 255, 0), "bbox": (50, 280, 180, 380), "label": "taxi"},
        {"shape": "rectangle", "color": (0, 0, 255), "bbox": (200, 290, 320, 375), "label": "car"},
        {"shape": "ellipse", "color": (255, 200, 150), "bbox": (400, 250, 430, 300), "label": "person"},
        {"shape": "rectangle", "color": (50, 50, 50), "bbox": (550, 50, 580, 200), "label": "traffic_light"},
        {"shape": "ellipse", "color": (255, 0, 0), "bbox": (555, 60, 575, 90), "label": "red_light"},
    ]
    create_simple_image("street_scene.jpg", street_objects, background_color=(200, 200, 220))
    samples.append({
        "id": "img_003",
        "name": "street_scene",
        "file": "street_scene.jpg",
        "expected_objects": ["car", "taxi", "person", "traffic_light"],
        "scenario": "urban_street"
    })
    
    # Sample 4: Kitchen scene
    kitchen_objects = [
        {"shape": "rectangle", "color": (200, 200, 200), "bbox": (0, 300, 640, 480), "label": "counter"},
        {"shape": "ellipse", "color": (150, 150, 150), "bbox": (100, 250, 200, 350), "label": "pot"},
        {"shape": "rectangle", "color": (255, 255, 255), "bbox": (250, 280, 380, 380), "label": "plate"},
        {"shape": "ellipse", "color": (255, 0, 0), "bbox": (450, 290, 520, 360), "label": "tomato"},
        {"shape": "ellipse", "color": (255, 200, 150), "bbox": (500, 100, 580, 250), "label": "person"},
    ]
    create_simple_image("kitchen_scene.jpg", kitchen_objects, background_color=(255, 250, 240))
    samples.append({
        "id": "img_004",
        "name": "kitchen_scene",
        "file": "kitchen_scene.jpg",
        "expected_objects": ["pot", "plate", "person"],
        "scenario": "indoor_kitchen"
    })
    
    # Sample 5: Beach scene
    beach_objects = [
        {"shape": "rectangle", "color": (194, 178, 128), "bbox": (0, 350, 640, 480), "label": "sand"},
        {"shape": "rectangle", "color": (0, 105, 148), "bbox": (0, 150, 640, 350), "label": "ocean"},
        {"shape": "polygon", "color": (255, 165, 0), "bbox": (100, 300, 200, 450), "label": "umbrella"},
        {"shape": "ellipse", "color": (255, 200, 150), "bbox": (300, 320, 370, 420), "label": "person"},
        {"shape": "ellipse", "color": (255, 255, 0), "bbox": (550, 30, 620, 100), "label": "sun"},
    ]
    create_simple_image("beach_scene.jpg", beach_objects)
    samples.append({
        "id": "img_005",
        "name": "beach_scene",
        "file": "beach_scene.jpg",
        "expected_objects": ["umbrella", "person", "ocean"],
        "scenario": "outdoor_beach"
    })
    
    # Write metadata
    for sample in samples:
        meta_path = SAMPLES_DIR / "images" / f"{sample['name']}_meta.json"
        meta_path.write_text(json.dumps({
            "id": sample["id"],
            "name": sample["name"],
            "file": sample["file"],
            "expected_objects": sample["expected_objects"],
            "scenario": sample["scenario"],
            "created_at": datetime.now().isoformat(),
            "note": "Synthetic image with shapes. YOLO may not detect these. Use real photos for production testing."
        }, indent=2))
    
    print(f"✓ Created {len(samples)} image samples")
    return samples


def create_audio_samples() -> list[dict]:
    """Create audio scenario metadata (actual audio extraction is mocked).
    
    Since AudioExtractor uses mock mode, we create metadata files
    describing audio scenarios for testing cross-modal interactions.
    """
    samples = [
        {
            "id": "audio_001",
            "name": "dog_barking",
            "mock_scenario": "dog_barking",
            "description": "Audio of a dog barking in a park",
            "expected_entities": [{"label": "dog", "type": "ANIMAL", "confidence": 0.88}],
            "pairs_with": ["text_002", "img_002"]  # Park scenes
        },
        {
            "id": "audio_002",
            "name": "office_sounds",
            "mock_scenario": "office_sounds",
            "description": "Office environment with keyboard typing and chatter",
            "expected_entities": [{"label": "office", "type": "LOCATION", "confidence": 0.75}],
            "pairs_with": ["img_001"]  # Office scene
        },
        {
            "id": "audio_003",
            "name": "rainy_weather",
            "mock_scenario": "rainy_weather",
            "description": "Rain sounds indicating bad weather",
            "expected_entities": [{"label": "raining", "type": "WEATHER", "confidence": 0.90}],
            "pairs_with": ["text_003"],  # Weather report
            "contradicts": ["text_005"]  # Beach scene (sunny)
        },
        {
            "id": "audio_004",
            "name": "sunny_weather",
            "mock_scenario": "sunny_weather",
            "description": "Birds chirping indicating sunny weather",
            "expected_entities": [{"label": "sunny", "type": "WEATHER", "confidence": 0.85}],
            "pairs_with": ["img_005"]  # Beach scene
        },
        {
            "id": "audio_005",
            "name": "cat_meowing",
            "mock_scenario": "cat_meowing",
            "description": "Cat meowing sounds",
            "expected_entities": [{"label": "cat", "type": "ANIMAL", "confidence": 0.87}],
            "contradicts": ["text_002", "audio_001"]  # Dog scenes
        },
    ]
    
    for sample in samples:
        meta_path = SAMPLES_DIR / "audio" / f"{sample['name']}_meta.json"
        meta_path.write_text(json.dumps({
            **sample,
            "created_at": datetime.now().isoformat(),
            "note": "Mock audio scenario. Use mock_scenario parameter with AudioExtractor."
        }, indent=2))
    
    print(f"✓ Created {len(samples)} audio sample metadata files")
    return samples


def create_multimodal_scenarios() -> list[dict]:
    """Create multimodal test scenarios combining text, image, and audio."""
    scenarios = [
        {
            "id": "multi_001",
            "name": "park_complete",
            "description": "Complete park scene with text, image, and audio",
            "text": "text_002",  # Park scene text
            "image": "img_002",  # Park scene image
            "audio": "audio_001",  # Dog barking
            "expected_agreement": "high",  # All modalities agree (dog, park)
            "expected_confidence": 0.75,
        },
        {
            "id": "multi_002",
            "name": "office_complete",
            "description": "Office scene with text, image, and audio",
            "text": "text_001",  # Tech announcement
            "image": "img_001",  # Office scene
            "audio": "audio_002",  # Office sounds
            "expected_agreement": "medium",  # Partial agreement
            "expected_confidence": 0.70,
        },
        {
            "id": "multi_003",
            "name": "weather_contradiction",
            "description": "Sunny text contradicted by rainy audio",
            "text": "text_005",  # Street scene (implicitly fine weather)
            "image": "img_005",  # Beach (sunny)
            "audio": "audio_003",  # Rainy weather
            "expected_agreement": "low",  # Contradiction
            "expected_confidence": 0.45,
        },
        {
            "id": "multi_004",
            "name": "animal_contradiction",
            "description": "Dog in text/image but cat audio",
            "text": "text_002",  # Dog playing
            "image": "img_002",  # Park with dog
            "audio": "audio_005",  # Cat meowing
            "expected_agreement": "low",  # Contradiction
            "expected_confidence": 0.40,
        },
        {
            "id": "multi_005",
            "name": "beach_sunny",
            "description": "Beach scene with sunny audio",
            "text": None,  # No text
            "image": "img_005",  # Beach scene
            "audio": "audio_004",  # Sunny weather
            "expected_agreement": "high",  # Agreement
            "expected_confidence": 0.65,
        },
    ]
    
    for scenario in scenarios:
        meta_path = SAMPLES_DIR / "multimodal" / f"{scenario['name']}_scenario.json"
        meta_path.write_text(json.dumps({
            **scenario,
            "created_at": datetime.now().isoformat()
        }, indent=2))
    
    print(f"✓ Created {len(scenarios)} multimodal scenario files")
    return scenarios


def create_video_samples() -> list[dict]:
    """Create video sample metadata (frame sequences from images).
    
    Since video processing extracts frames, we can simulate video
    by treating image sequences as frames.
    """
    samples = [
        {
            "id": "video_001",
            "name": "park_activity",
            "description": "Simulated video of park activity",
            "frames": ["park_scene.jpg"],  # Could be expanded to multiple frames
            "fps": 30,
            "duration_seconds": 5,
            "expected_objects_per_frame": ["dog", "ball", "bench", "tree"],
        },
        {
            "id": "video_002",
            "name": "street_traffic",
            "description": "Simulated video of street traffic",
            "frames": ["street_scene.jpg"],
            "fps": 30,
            "duration_seconds": 10,
            "expected_objects_per_frame": ["car", "taxi", "person", "traffic_light"],
        },
    ]
    
    for sample in samples:
        meta_path = SAMPLES_DIR / "video" / f"{sample['name']}_meta.json"
        meta_path.write_text(json.dumps({
            **sample,
            "created_at": datetime.now().isoformat(),
            "note": "Simulated video using static frames. For real video, provide .mp4 files."
        }, indent=2))
    
    print(f"✓ Created {len(samples)} video sample metadata files")
    return samples


def main() -> None:
    """Generate all sample data."""
    print("\n" + "=" * 60)
    print("GENERATING SCL SAMPLE DATA")
    print("=" * 60 + "\n")
    
    create_directories()
    text_samples = create_text_samples()
    image_samples = create_image_samples()
    audio_samples = create_audio_samples()
    video_samples = create_video_samples()
    multimodal_scenarios = create_multimodal_scenarios()
    
    # Summary
    print("\n" + "=" * 60)
    print("SAMPLE DATA SUMMARY")
    print("=" * 60)
    print(f"  Text samples:       {len(text_samples)}")
    print(f"  Image samples:      {len(image_samples)}")
    print(f"  Audio samples:      {len(audio_samples)}")
    print(f"  Video samples:      {len(video_samples)}")
    print(f"  Multimodal scenarios: {len(multimodal_scenarios)}")
    print(f"\n  Total: {len(text_samples) + len(image_samples) + len(audio_samples) + len(video_samples) + len(multimodal_scenarios)} samples")
    print(f"  Location: {SAMPLES_DIR}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
