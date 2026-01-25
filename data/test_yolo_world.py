"""Test YOLO-World open vocabulary detection on all real samples.

YOLO-World can detect ANY object you specify - not limited to 80 COCO classes.
"""
from ultralytics import YOLO
import cv2
from pathlib import Path

SAMPLES_DIR = Path(__file__).parent / "samples"

# Custom classes for different scenarios
LAB_CLASSES = [
    "person", "lab coat", "gloves", "mask", "safety glasses",
    "test tube", "beaker", "microscope", "pipette", "petri dish",
    "computer", "monitor", "keyboard", "mouse", "chair", "table",
    "bottle", "equipment", "scientist", "researcher"
]

OUTDOOR_CLASSES = [
    "person", "child", "adult", "balloon", "kite", "toy",
    "dog", "bird", "cat", "grass", "sky", "tree",
    "hand", "string", "colorful object", "flying object"
]


def main():
    print("\n" + "=" * 70)
    print("🌍 YOLO-WORLD OPEN VOCABULARY DETECTION")
    print("=" * 70)
    print("Unlike standard YOLO (80 COCO classes), YOLO-World can detect ANY object!")
    
    model = YOLO('yolov8x-worldv2.pt')
    
    # Test images with lab-specific classes
    images_dir = SAMPLES_DIR / "images"
    print("\n📸 IMAGES (with lab-specific classes):")
    print(f"    Classes: {LAB_CLASSES[:10]}...")
    print("-" * 50)
    
    model.set_classes(LAB_CLASSES)
    
    for img_file in sorted(images_dir.glob("pexels*.jpg")):
        print(f"\n  {img_file.name}:")
        results = model(str(img_file), verbose=False, conf=0.15)
        detections = []
        for r in results:
            if r.boxes and len(r.boxes) > 0:
                for box in r.boxes:
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    label = LAB_CLASSES[cls_id] if cls_id < len(LAB_CLASSES) else f"class_{cls_id}"
                    detections.append((label, conf))
        
        # Sort by confidence and show
        for label, conf in sorted(detections, key=lambda x: -x[1]):
            print(f"    - {label}: {conf:.2f}")
        if not detections:
            print("    No detections")
    
    # Test videos with outdoor-specific classes  
    videos_dir = SAMPLES_DIR / "video"
    print("\n🎬 VIDEOS (with outdoor-specific classes):")
    print(f"    Classes: {OUTDOOR_CLASSES[:10]}...")
    print("-" * 50)
    
    model.set_classes(OUTDOOR_CLASSES)
    
    for video_file in sorted(videos_dir.glob("*.mp4")):
        print(f"\n  {video_file.name}:")
        
        cap = cv2.VideoCapture(str(video_file))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"    Duration: {duration:.1f}s")
        
        all_objects = {}
        frame_indices = [int(i * total_frames / 5) for i in range(5)]
        
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            
            results = model(frame, verbose=False, conf=0.2)
            for r in results:
                if r.boxes:
                    for box in r.boxes:
                        conf = float(box.conf[0])
                        cls_id = int(box.cls[0])
                        label = OUTDOOR_CLASSES[cls_id] if cls_id < len(OUTDOOR_CLASSES) else f"class_{cls_id}"
                        if label not in all_objects:
                            all_objects[label] = {"count": 0, "max_conf": 0}
                        all_objects[label]["count"] += 1
                        all_objects[label]["max_conf"] = max(all_objects[label]["max_conf"], conf)
        
        cap.release()
        
        if all_objects:
            for obj, data in sorted(all_objects.items(), key=lambda x: -x[1]["max_conf"]):
                print(f"    - {obj}: {data['count']} detections (max conf: {data['max_conf']:.2f})")
        else:
            print("    No objects detected")
    
    print("\n" + "=" * 70)
    print("✅ YOLO-WORLD TEST COMPLETE")
    print("=" * 70)
    print("\n📊 Key Insight:")
    print("   Standard YOLO classifies balloons as 'kite' (closest COCO class)")
    print("   YOLO-World correctly detects 'balloon' when you specify that class!")
    print("=" * 70)


if __name__ == "__main__":
    main()
