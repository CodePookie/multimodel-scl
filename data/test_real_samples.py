"""Test SCL with real images and videos from samples folder.

Run with: python -m data.test_real_samples
"""

import json
import time
from pathlib import Path

# Video processing
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("⚠️  OpenCV not installed. Video processing disabled.")
    print("   Install with: pip install opencv-python")

from src.extractors.image_extractor import ImageExtractor
from src.extractors.text_extractor import TextExtractor
from src.core.merger import SemanticMerger
from src.confidence.scorer import ConfidenceScorer

SAMPLES_DIR = Path(__file__).parent / "samples"


def process_image(image_path: Path, extractor: ImageExtractor) -> dict:
    """Process a single image and return results."""
    print(f"\n{'='*70}")
    print(f"📸 IMAGE: {image_path.name}")
    print('='*70)
    
    start = time.perf_counter()
    entities, relations = extractor.extract(str(image_path))
    latency_ms = (time.perf_counter() - start) * 1000
    
    print(f"\n⏱️  Latency: {latency_ms:.1f}ms")
    print(f"📦 Objects Detected: {len(entities)}")
    print(f"🔗 Spatial Relations: {len(relations)}")
    
    if entities:
        print("\n🎯 Detected Objects:")
        for i, entity in enumerate(entities, 1):
            bbox = entity.attributes.get("bounding_box", [])
            bbox_str = f"[{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]" if bbox else "N/A"
            print(f"   {i}. {entity.label:15} (conf: {entity.confidence:.2f}) bbox: {bbox_str}")
    else:
        print("\n⚠️  No objects detected by YOLO")
    
    if relations:
        print("\n🔗 Spatial Relations:")
        # Build entity ID to label map
        id_to_label = {e.id: e.label for e in entities}
        for rel in relations[:10]:  # Limit to 10
            src_label = id_to_label.get(rel.source, rel.source)
            tgt_label = id_to_label.get(rel.target, rel.target)
            print(f"   • {src_label} --[{rel.label}]--> {tgt_label}")
    
    return {
        "file": image_path.name,
        "entities": len(entities),
        "relations": len(relations),
        "latency_ms": latency_ms,
        "objects": [{"label": e.label, "confidence": e.confidence} for e in entities]
    }


def process_video(video_path: Path, extractor: ImageExtractor, max_frames: int = 10) -> dict:
    """Process a video by extracting key frames."""
    if not CV2_AVAILABLE:
        print(f"\n⚠️  Skipping video {video_path.name} - OpenCV not available")
        return {"file": video_path.name, "error": "OpenCV not installed"}
    
    print(f"\n{'='*70}")
    print(f"🎬 VIDEO: {video_path.name}")
    print('='*70)
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ Failed to open video: {video_path}")
        return {"file": video_path.name, "error": "Failed to open"}
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"\n📊 Video Properties:")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps:.1f}")
    print(f"   Duration: {duration:.1f}s ({total_frames} frames)")
    
    # Sample frames evenly
    frame_interval = max(1, total_frames // max_frames)
    all_entities = []
    frame_results = []
    
    print(f"\n🔄 Processing {min(max_frames, total_frames)} frames (every {frame_interval} frames)...")
    
    start_total = time.perf_counter()
    frame_idx = 0
    processed = 0
    
    while processed < max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to RGB and save temp file for YOLO
        temp_path = SAMPLES_DIR / "temp_frame.jpg"
        cv2.imwrite(str(temp_path), frame)
        
        start = time.perf_counter()
        entities, relations = extractor.extract(str(temp_path))
        latency_ms = (time.perf_counter() - start) * 1000
        
        timestamp = frame_idx / fps if fps > 0 else 0
        
        if entities:
            frame_results.append({
                "frame": frame_idx,
                "timestamp": f"{timestamp:.1f}s",
                "objects": [e.label for e in entities],
                "count": len(entities),
                "latency_ms": latency_ms
            })
            all_entities.extend(entities)
        
        print(f"   Frame {frame_idx:4d} ({timestamp:5.1f}s): {len(entities):2d} objects | {latency_ms:.0f}ms")
        
        frame_idx += frame_interval
        processed += 1
    
    total_time = (time.perf_counter() - start_total) * 1000
    cap.release()
    
    # Clean up temp file
    temp_path = SAMPLES_DIR / "temp_frame.jpg"
    if temp_path.exists():
        temp_path.unlink()
    
    # Aggregate unique objects across all frames
    object_counts = {}
    for entity in all_entities:
        label = entity.label
        if label not in object_counts:
            object_counts[label] = {"count": 0, "max_conf": 0}
        object_counts[label]["count"] += 1
        object_counts[label]["max_conf"] = max(object_counts[label]["max_conf"], entity.confidence)
    
    print(f"\n📊 Aggregated Results ({processed} frames processed in {total_time:.0f}ms):")
    print(f"   Total detections: {len(all_entities)}")
    
    if object_counts:
        print("\n🎯 Objects Detected Across Video:")
        for label, stats in sorted(object_counts.items(), key=lambda x: -x[1]["count"]):
            print(f"   • {label:15}: appeared in {stats['count']:3d} detections (max conf: {stats['max_conf']:.2f})")
    
    return {
        "file": video_path.name,
        "resolution": f"{width}x{height}",
        "duration_s": duration,
        "frames_processed": processed,
        "total_detections": len(all_entities),
        "unique_objects": list(object_counts.keys()),
        "object_counts": object_counts,
        "total_time_ms": total_time
    }


def run_multimodal_analysis(image_results: list, video_results: list):
    """Combine results and compute overall statistics."""
    print(f"\n{'='*70}")
    print("📊 MULTIMODAL ANALYSIS SUMMARY")
    print('='*70)
    
    # Aggregate all unique objects
    all_objects = set()
    
    for result in image_results:
        for obj in result.get("objects", []):
            all_objects.add(obj["label"])
    
    for result in video_results:
        all_objects.update(result.get("unique_objects", []))
    
    print(f"\n🖼️  Images Processed: {len(image_results)}")
    print(f"🎬 Videos Processed: {len(video_results)}")
    print(f"🎯 Unique Object Types: {len(all_objects)}")
    
    if all_objects:
        print(f"\n📦 All Detected Object Types:")
        for obj in sorted(all_objects):
            print(f"   • {obj}")
    
    # Compute statistics
    total_image_latency = sum(r.get("latency_ms", 0) for r in image_results)
    total_video_time = sum(r.get("total_time_ms", 0) for r in video_results)
    
    print(f"\n⏱️  Performance:")
    print(f"   Image processing total: {total_image_latency:.0f}ms")
    print(f"   Video processing total: {total_video_time:.0f}ms")
    
    return {
        "images_processed": len(image_results),
        "videos_processed": len(video_results),
        "unique_objects": list(all_objects),
        "total_image_latency_ms": total_image_latency,
        "total_video_time_ms": total_video_time
    }


def main():
    print("\n" + "="*70)
    print("🚀 SCL REAL SAMPLE TESTING (YOLO-World)")
    print("="*70)
    print("Processing real images and videos with YOLO-World open vocabulary detection...")
    
    # Initialize extractor with YOLO-World (default)
    print("\n📥 Loading YOLO-World model...")
    start = time.perf_counter()
    image_extractor = ImageExtractor()  # Uses yolov8x-worldv2.pt by default
    load_time = (time.perf_counter() - start) * 1000
    print(f"✅ Model loaded in {load_time:.0f}ms")
    print(f"   Model: {image_extractor.model_name}")
    print(f"   Classes: {len(image_extractor.custom_classes)} custom classes")
    
    image_results = []
    video_results = []
    
    # Process images
    images_dir = SAMPLES_DIR / "images"
    if images_dir.exists():
        # Find real images (not synthetic ones with _scene suffix)
        image_files = [f for f in images_dir.glob("*.jpg") 
                       if not f.stem.endswith("_scene") and not f.stem.startswith("temp")]
        image_files.extend(images_dir.glob("*.png"))
        image_files.extend(images_dir.glob("*.jpeg"))
        
        # Also include synthetic for comparison
        synthetic_files = [f for f in images_dir.glob("*_scene.jpg")]
        
        print(f"\n📸 Found {len(image_files)} real images + {len(synthetic_files)} synthetic images")
        
        for img_path in sorted(image_files):
            result = process_image(img_path, image_extractor)
            image_results.append(result)
        
        # Optionally process synthetic for comparison
        if synthetic_files:
            print(f"\n--- Synthetic Images (for comparison) ---")
            for img_path in sorted(synthetic_files)[:2]:  # Just 2 for comparison
                result = process_image(img_path, image_extractor)
                result["synthetic"] = True
    
    # Process videos
    video_dir = SAMPLES_DIR / "video"
    if video_dir.exists():
        video_files = list(video_dir.glob("*.mp4"))
        video_files.extend(video_dir.glob("*.avi"))
        video_files.extend(video_dir.glob("*.mov"))
        
        print(f"\n🎬 Found {len(video_files)} videos")
        
        for video_path in sorted(video_files):
            result = process_video(video_path, image_extractor, max_frames=5)
            video_results.append(result)
    
    # Summary
    summary = run_multimodal_analysis(image_results, video_results)
    
    # Save results
    output_path = SAMPLES_DIR.parent.parent / "logs" / "real_samples_results.json"
    output_path.parent.mkdir(exist_ok=True)
    
    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "images": image_results,
        "videos": video_results,
        "summary": summary
    }
    
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n💾 Results saved to: {output_path}")
    print("\n" + "="*70)
    print("✅ REAL SAMPLE TESTING COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
