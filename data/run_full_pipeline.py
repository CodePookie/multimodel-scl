"""Run full SCL pipeline on real samples with all modalities.

Downloads required models and processes:
- Text samples with spaCy (en_core_web_lg)
- Image samples with YOLOv8 (yolov8s.pt)
- Video samples with YOLOv8 (frame extraction)
- Audio samples (mock mode - real audio requires additional setup)

Run with: python -m data.run_full_pipeline
"""

import json
import time
import sys
from pathlib import Path
from datetime import datetime

# Video processing
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

SAMPLES_DIR = Path(__file__).parent / "samples"
LOGS_DIR = Path(__file__).parent.parent / "logs"


def print_header(title: str, char: str = "="):
    """Print a formatted header."""
    width = 80
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


def check_and_download_models():
    """Check and download required models."""
    print_header("🔧 MODEL VERIFICATION & DOWNLOAD", "═")
    
    models_status = {}
    
    # 1. Check spaCy models
    print("\n📚 Checking spaCy NLP models...")
    import spacy
    
    spacy_models = ["en_core_web_lg", "en_core_web_sm", "en_core_web_trf"]
    for model in spacy_models:
        installed = spacy.util.is_package(model)
        status = "✅ Installed" if installed else "❌ Missing"
        print(f"   {model}: {status}")
        models_status[f"spacy_{model}"] = installed
    
    # Download missing spaCy models
    for model in ["en_core_web_lg"]:  # Only download lg if missing
        if not spacy.util.is_package(model):
            print(f"\n   📥 Downloading {model}...")
            import subprocess
            subprocess.run([sys.executable, "-m", "spacy", "download", model], 
                         capture_output=True)
            print(f"   ✅ {model} downloaded")
    
    # 2. Check YOLOv8 model
    print("\n🎯 Checking YOLOv8 object detection model...")
    yolo_path = Path.home() / ".cache" / "ultralytics" / "yolov8s.pt"
    # Alternative paths
    alt_paths = [
        Path("yolov8s.pt"),
        SAMPLES_DIR.parent.parent / "yolov8s.pt"
    ]
    
    yolo_found = yolo_path.exists() or any(p.exists() for p in alt_paths)
    
    if yolo_found:
        print(f"   yolov8s.pt: ✅ Available")
        models_status["yolov8s"] = True
    else:
        print(f"   yolov8s.pt: 📥 Will download on first use")
        models_status["yolov8s"] = "pending"
    
    # 3. Check OpenCV for video
    print("\n🎬 Checking video processing (OpenCV)...")
    if CV2_AVAILABLE:
        print(f"   opencv-python: ✅ Installed (v{cv2.__version__})")
        models_status["opencv"] = True
    else:
        print(f"   opencv-python: ❌ Not installed (video processing disabled)")
        models_status["opencv"] = False
    
    # 4. Audio (mock mode info)
    print("\n🔊 Audio processing status...")
    print(f"   Mode: Mock (simulated scenarios)")
    print(f"   Note: Real audio requires whisper/wav2vec2 (future work)")
    models_status["audio"] = "mock"
    
    return models_status


def process_text_samples():
    """Process all text samples with spaCy."""
    print_header("📝 TEXT EXTRACTION (spaCy en_core_web_lg)", "─")
    
    from src.extractors.text_extractor import TextExtractor
    from src.core.merger import SemanticMerger
    from src.confidence.scorer import ConfidenceScorer
    
    text_dir = SAMPLES_DIR / "text"
    results = []
    
    if not text_dir.exists():
        print("⚠️  No text samples found")
        return results
    
    # Load model
    print("\n📥 Loading spaCy model...")
    start = time.perf_counter()
    extractor = TextExtractor(model_name="en_core_web_lg")
    load_time = (time.perf_counter() - start) * 1000
    print(f"   Model loaded in {load_time:.0f}ms")
    
    merger = SemanticMerger()
    scorer = ConfidenceScorer()
    
    text_files = sorted(text_dir.glob("*.txt"))
    print(f"\n📄 Processing {len(text_files)} text files...\n")
    
    for txt_path in text_files:
        try:
            # Try UTF-8 first, fallback to latin-1
            try:
                text = txt_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                text = txt_path.read_text(encoding="latin-1")
            
            start = time.perf_counter()
            entities, relations = extractor.extract(text)
            latency = (time.perf_counter() - start) * 1000
            
            # Compute confidence
            core = merger.merge([(entities, relations)])
            confidence = scorer.compute(core)
            
            print(f"   📄 {txt_path.stem}")
            print(f"      Entities: {len(entities):3d} | Relations: {len(relations):2d} | "
                  f"Conf: {confidence:.2f} | {latency:.0f}ms")
            
            # Show top entities
            entity_types = {}
            for e in entities:
                t = e.type
                entity_types[t] = entity_types.get(t, 0) + 1
            
            type_summary = ", ".join(f"{t}:{c}" for t, c in sorted(entity_types.items()))
            print(f"      Types: {type_summary}")
            
            # Show sample entities
            sample = [e.label for e in entities[:5]]
            print(f"      Sample: {sample}")
            print()
            
            results.append({
                "file": txt_path.name,
                "text_length": len(text),
                "entities": len(entities),
                "relations": len(relations),
                "confidence": confidence,
                "latency_ms": latency,
                "entity_types": entity_types,
                "sample_entities": sample
            })
        except Exception as e:
            print(f"   ❌ {txt_path.name}: {e}")
            results.append({"file": txt_path.name, "error": str(e)})
    
    return results


def process_image_samples():
    """Process all image samples with YOLOv8."""
    print_header("🖼️  IMAGE EXTRACTION (YOLO-World)", "─")
    
    from src.extractors.image_extractor import ImageExtractor
    
    images_dir = SAMPLES_DIR / "images"
    results = []
    
    if not images_dir.exists():
        print("⚠️  No image samples found")
        return results
    
    # Load YOLO-World model (default)
    print("\n📥 Loading YOLO-World model...")
    start = time.perf_counter()
    extractor = ImageExtractor()  # Uses yolov8x-worldv2.pt by default
    load_time = (time.perf_counter() - start) * 1000
    print(f"   Model loaded in {load_time:.0f}ms")
    print(f"   Classes: {len(extractor.custom_classes)} custom classes")
    
    # Find all images
    image_files = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
        image_files.extend(images_dir.glob(ext))
    
    # Separate real vs synthetic
    real_images = [f for f in image_files if not f.stem.endswith("_scene")]
    synthetic_images = [f for f in image_files if f.stem.endswith("_scene")]
    
    print(f"\n🖼️  Processing {len(real_images)} real + {len(synthetic_images)} synthetic images...\n")
    
    all_images = [("real", f) for f in sorted(real_images)] + \
                 [("synthetic", f) for f in sorted(synthetic_images)]
    
    for img_type, img_path in all_images:
        try:
            start = time.perf_counter()
            entities, relations = extractor.extract(str(img_path))
            latency = (time.perf_counter() - start) * 1000
            
            marker = "📸" if img_type == "real" else "🎨"
            print(f"   {marker} {img_path.name}")
            print(f"      Objects: {len(entities):2d} | Relations: {len(relations):2d} | {latency:.0f}ms")
            
            if entities:
                objects = [(e.label, e.confidence) for e in entities]
                obj_str = ", ".join(f"{o[0]}({o[1]:.2f})" for o in objects[:5])
                print(f"      Detected: {obj_str}")
            else:
                print(f"      Detected: (none)")
            print()
            
            results.append({
                "file": img_path.name,
                "type": img_type,
                "objects_count": len(entities),
                "relations_count": len(relations),
                "latency_ms": latency,
                "objects": [{"label": e.label, "confidence": e.confidence} for e in entities]
            })
            
        except Exception as e:
            print(f"   ❌ {img_path.name}: {e}")
            results.append({"file": img_path.name, "error": str(e)})
    
    return results


def process_video_samples():
    """Process video samples with YOLO-World frame extraction."""
    print_header("🎬 VIDEO EXTRACTION (YOLO-World + OpenCV)", "─")
    
    if not CV2_AVAILABLE:
        print("\n⚠️  OpenCV not installed. Video processing disabled.")
        print("   Install with: pip install opencv-python")
        return []
    
    from src.extractors.image_extractor import ImageExtractor
    
    video_dir = SAMPLES_DIR / "video"
    results = []
    
    if not video_dir.exists():
        print("⚠️  No video samples found")
        return results
    
    # Load YOLO-World model (default)
    print("\n📥 Loading YOLO-World model...")
    extractor = ImageExtractor()  # Uses yolov8x-worldv2.pt by default
    print("   Model loaded (cached)")
    print(f"   Classes: {len(extractor.custom_classes)} custom classes")
    
    # Find videos
    video_files = []
    for ext in ["*.mp4", "*.avi", "*.mov", "*.mkv"]:
        video_files.extend(video_dir.glob(ext))
    
    print(f"\n🎬 Processing {len(video_files)} videos...\n")
    
    for video_path in sorted(video_files):
        print(f"   🎬 {video_path.name}")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"      ❌ Failed to open video")
            continue
        
        # Get properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"      Resolution: {width}x{height} | {fps:.0f}fps | {duration:.1f}s")
        
        # Sample 5 frames
        max_frames = 5
        frame_interval = max(1, total_frames // max_frames)
        all_entities = []
        frame_detections = []
        
        start_total = time.perf_counter()
        temp_path = SAMPLES_DIR / "temp_frame.jpg"
        
        for i in range(max_frames):
            frame_idx = i * frame_interval
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break
            
            cv2.imwrite(str(temp_path), frame)
            
            start = time.perf_counter()
            entities, relations = extractor.extract(str(temp_path))
            latency = (time.perf_counter() - start) * 1000
            
            timestamp = frame_idx / fps if fps > 0 else 0
            all_entities.extend(entities)
            frame_detections.append({
                "frame": frame_idx,
                "timestamp": timestamp,
                "objects": [e.label for e in entities],
                "latency_ms": latency
            })
        
        total_time = (time.perf_counter() - start_total) * 1000
        cap.release()
        
        # Clean up temp file
        if temp_path.exists():
            temp_path.unlink()
        
        # Aggregate
        object_counts = {}
        for e in all_entities:
            label = e.label
            if label not in object_counts:
                object_counts[label] = {"count": 0, "max_conf": 0}
            object_counts[label]["count"] += 1
            object_counts[label]["max_conf"] = max(object_counts[label]["max_conf"], e.confidence)
        
        print(f"      Frames: {len(frame_detections)} | Detections: {len(all_entities)} | {total_time:.0f}ms")
        
        if object_counts:
            obj_summary = ", ".join(f"{k}({v['count']})" for k, v in 
                                   sorted(object_counts.items(), key=lambda x: -x[1]["count"])[:5])
            print(f"      Objects: {obj_summary}")
        print()
        
        results.append({
            "file": video_path.name,
            "resolution": f"{width}x{height}",
            "fps": fps,
            "duration_s": duration,
            "frames_processed": len(frame_detections),
            "total_detections": len(all_entities),
            "unique_objects": list(object_counts.keys()),
            "object_counts": object_counts,
            "total_time_ms": total_time,
            "frame_details": frame_detections
        })
    
    return results


def process_audio_samples():
    """Process audio samples (mock mode)."""
    print_header("🔊 AUDIO EXTRACTION (Mock Mode)", "─")
    
    from src.extractors.audio_extractor import AudioExtractor
    
    audio_dir = SAMPLES_DIR / "audio"
    results = []
    
    if not audio_dir.exists():
        print("⚠️  No audio samples found")
        return results
    
    # Get available scenarios from meta files
    scenarios = []
    for meta_file in sorted(audio_dir.glob("*_meta.json")):
        meta = json.loads(meta_file.read_text())
        scenarios.append(meta)
    
    print(f"\n🔊 Processing {len(scenarios)} audio scenarios (mock mode)...\n")
    print("   Note: Real audio processing requires Whisper/wav2vec2\n")
    
    for scenario in scenarios:
        name = scenario.get("name", "unknown")
        mock_id = scenario.get("mock_scenario", name)
        description = scenario.get("description", "")
        
        start = time.perf_counter()
        extractor = AudioExtractor(mock_scenario=mock_id)
        entities, relations = extractor.extract(None)
        latency = (time.perf_counter() - start) * 1000
        
        print(f"   🔊 {name}")
        print(f"      Description: {description[:60]}...")
        print(f"      Entities: {len(entities)} | {latency:.1f}ms")
        
        if entities:
            labels = [e.label for e in entities]
            print(f"      Extracted: {labels}")
        print()
        
        results.append({
            "scenario": name,
            "mock_id": mock_id,
            "description": description,
            "entities_count": len(entities),
            "entities": [{"label": e.label, "confidence": e.confidence} for e in entities],
            "latency_ms": latency
        })
    
    return results


def run_multimodal_fusion(text_results, image_results, video_results, audio_results):
    """Run multimodal fusion on combined results."""
    print_header("🔀 MULTIMODAL FUSION ANALYSIS", "═")
    
    from src.core.merger import SemanticMerger
    from src.confidence.scorer import ConfidenceScorer
    from src.extractors.text_extractor import TextExtractor
    from src.extractors.image_extractor import ImageExtractor
    from src.extractors.audio_extractor import AudioExtractor
    
    # Example: Combine a text + image + audio scenario
    print("\n📊 Sample Multimodal Scenario:")
    print("   Text: park_scene.txt")
    print("   Image: pexels-gustavo-fring-4148832.jpg (people)")
    print("   Audio: dog_barking (mock)")
    print()
    
    text_extractor = TextExtractor(model_name="en_core_web_lg")
    image_extractor = ImageExtractor()  # Uses YOLO-World by default
    audio_extractor = AudioExtractor(mock_scenario="dog_barking")
    merger = SemanticMerger()
    scorer = ConfidenceScorer()
    
    # Extract from each modality
    text_path = SAMPLES_DIR / "text" / "park_scene.txt"
    image_path = SAMPLES_DIR / "images" / "pexels-gustavo-fring-4148832.jpg"
    
    extractions = []
    
    if text_path.exists():
        text = text_path.read_text(encoding="utf-8")
        text_ent, text_rel = text_extractor.extract(text)
        extractions.append((text_ent, text_rel))
        print(f"   Text: {len(text_ent)} entities, {len(text_rel)} relations")
    
    if image_path.exists():
        img_ent, img_rel = image_extractor.extract(str(image_path))
        extractions.append((img_ent, img_rel))
        print(f"   Image: {len(img_ent)} entities, {len(img_rel)} relations")
    
    audio_ent, audio_rel = audio_extractor.extract(None)
    extractions.append((audio_ent, audio_rel))
    print(f"   Audio: {len(audio_ent)} entities, {len(audio_rel)} relations")
    
    # Merge
    print("\n🔀 Merging modalities...")
    merged_core = merger.merge(extractions)
    confidence = scorer.compute(merged_core)
    
    print(f"\n📊 Fused Semantic Core:")
    print(f"   Total Entities: {len(merged_core.entities)}")
    print(f"   Total Relations: {len(merged_core.relations)}")
    print(f"   Modalities: {merged_core.meta.modalities_present}")
    print(f"   Confidence: {confidence:.2%}")
    
    # Cross-modal entities
    modality_entities = {}
    for e in merged_core.entities:
        m = e.source_modality
        if m not in modality_entities:
            modality_entities[m] = []
        modality_entities[m].append(e.label)
    
    print("\n   Entities by Modality:")
    for m, entities in modality_entities.items():
        sample = entities[:5]
        print(f"      {m}: {sample}{'...' if len(entities) > 5 else ''}")
    
    return {
        "scenario": "park_multimodal",
        "total_entities": len(merged_core.entities),
        "total_relations": len(merged_core.relations),
        "modalities": merged_core.meta.modalities_present,
        "confidence": confidence,
        "entities_by_modality": {m: len(e) for m, e in modality_entities.items()}
    }


def print_summary(all_results):
    """Print comprehensive summary."""
    print_header("📊 COMPREHENSIVE SUMMARY", "═")
    
    text = all_results.get("text", [])
    images = all_results.get("images", [])
    videos = all_results.get("videos", [])
    audio = all_results.get("audio", [])
    
    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│                     PROCESSING RESULTS                          │")
    print("├─────────────────────────────────────────────────────────────────┤")
    
    # Text
    total_entities = sum(t.get("entities", 0) for t in text)
    total_relations = sum(t.get("relations", 0) for t in text)
    avg_conf = sum(t.get("confidence", 0) for t in text) / len(text) if text else 0
    print(f"│ 📝 TEXT       │ Files: {len(text):3d} │ Entities: {total_entities:4d} │ Avg Conf: {avg_conf:.2f} │")
    
    # Images
    total_objects = sum(i.get("objects_count", 0) for i in images)
    real_count = sum(1 for i in images if i.get("type") == "real")
    print(f"│ 🖼️  IMAGES     │ Files: {len(images):3d} │ Objects:  {total_objects:4d} │ Real: {real_count:3d}      │")
    
    # Videos
    total_detections = sum(v.get("total_detections", 0) for v in videos)
    total_frames = sum(v.get("frames_processed", 0) for v in videos)
    print(f"│ 🎬 VIDEOS     │ Files: {len(videos):3d} │ Detect:   {total_detections:4d} │ Frames: {total_frames:3d}   │")
    
    # Audio
    audio_entities = sum(a.get("entities_count", 0) for a in audio)
    print(f"│ 🔊 AUDIO      │ Files: {len(audio):3d} │ Entities: {audio_entities:4d} │ Mode: Mock    │")
    
    print("└─────────────────────────────────────────────────────────────────┘")
    
    # Unique objects across all modalities
    all_objects = set()
    for img in images:
        for obj in img.get("objects", []):
            all_objects.add(obj.get("label", ""))
    for vid in videos:
        all_objects.update(vid.get("unique_objects", []))
    
    if all_objects:
        print(f"\n🎯 Unique Visual Objects Detected: {len(all_objects)}")
        print(f"   {sorted(all_objects)}")


def main():
    """Run complete pipeline on all samples."""
    print("\n" + "═" * 80)
    print("  🚀 SCL FULL PIPELINE EXECUTION - ALL MODALITIES")
    print("═" * 80)
    print(f"\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Step 1: Check and download models
    models_status = check_and_download_models()
    
    # Step 2: Process each modality
    all_results = {}
    
    # Text
    all_results["text"] = process_text_samples()
    
    # Images
    all_results["images"] = process_image_samples()
    
    # Videos
    all_results["videos"] = process_video_samples()
    
    # Audio
    all_results["audio"] = process_audio_samples()
    
    # Step 3: Multimodal fusion example
    fusion_result = run_multimodal_fusion(
        all_results["text"],
        all_results["images"],
        all_results["videos"],
        all_results["audio"]
    )
    all_results["fusion"] = fusion_result
    
    # Step 4: Summary
    print_summary(all_results)
    
    # Save results
    LOGS_DIR.mkdir(exist_ok=True)
    output_path = LOGS_DIR / "full_pipeline_results.json"
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "models": models_status,
            "results": all_results
        }, f, indent=2, default=str)
    
    print(f"\n💾 Results saved to: {output_path}")
    print("\n" + "═" * 80)
    print("  ✅ FULL PIPELINE EXECUTION COMPLETE")
    print("═" * 80 + "\n")


if __name__ == "__main__":
    main()
