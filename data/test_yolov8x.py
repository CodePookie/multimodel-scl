"""Test YOLOv8x (extra-large) on all real samples."""
from ultralytics import YOLO
import cv2
from pathlib import Path

SAMPLES_DIR = Path(__file__).parent / "samples"

def main():
    print("\n" + "=" * 70)
    print("🔍 YOLOv8x DETECTION TEST (Most Accurate Model)")
    print("=" * 70)
    
    model = YOLO('yolov8x.pt')
    
    # Test images
    images_dir = SAMPLES_DIR / "images"
    print("\n📸 IMAGES:")
    print("-" * 50)
    
    for img_file in sorted(images_dir.glob("pexels*.jpg")):
        print(f"\n  {img_file.name}:")
        results = model(str(img_file), verbose=False, conf=0.25)
        for r in results:
            if r.boxes and len(r.boxes) > 0:
                for box in r.boxes:
                    conf = float(box.conf[0])
                    label = r.names[int(box.cls[0])]
                    print(f"    - {label}: {conf:.2f}")
            else:
                print("    No detections")
    
    # Test videos
    videos_dir = SAMPLES_DIR / "video"
    print("\n🎬 VIDEOS:")
    print("-" * 50)
    
    for video_file in sorted(videos_dir.glob("*.mp4")):
        print(f"\n  {video_file.name}:")
        
        cap = cv2.VideoCapture(str(video_file))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"    Duration: {duration:.1f}s, Frames: {total_frames}")
        
        all_objects = {}
        frame_indices = [int(i * total_frames / 5) for i in range(5)]
        
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            
            results = model(frame, verbose=False, conf=0.3)
            for r in results:
                if r.boxes:
                    for box in r.boxes:
                        conf = float(box.conf[0])
                        label = r.names[int(box.cls[0])]
                        if label not in all_objects:
                            all_objects[label] = {"count": 0, "max_conf": 0, "frames": set()}
                        all_objects[label]["count"] += 1
                        all_objects[label]["max_conf"] = max(all_objects[label]["max_conf"], conf)
                        all_objects[label]["frames"].add(idx)
        
        cap.release()
        
        if all_objects:
            for obj, data in sorted(all_objects.items(), key=lambda x: -x[1]["max_conf"]):
                unique_frames = len(data["frames"])
                print(f"    - {obj}: {data['count']} detections in {unique_frames} frames (max conf: {data['max_conf']:.2f})")
        else:
            print("    No objects detected")
    
    print("\n" + "=" * 70)
    print("✅ YOLOv8x TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
