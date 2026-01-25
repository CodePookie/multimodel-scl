#!/usr/bin/env python3
"""
Video Captioning Demo
=====================
Demonstrates BLIP-2 captioning + YOLO-World detection for video analysis.
Generates natural language descriptions like:
- "A horse is running around in green lush grass"
- "A woman giving speech on news channel"
- "A child is cooking in the kitchen"
"""

import sys
from pathlib import Path
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.extractors.video_extractor import VideoExtractor


def format_time(seconds: float) -> str:
    """Format seconds as [HH:MM:SS] or [MM:SS]."""
    if seconds >= 3600:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    else:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"[{minutes:02d}:{secs:02d}]"


def demo_video_captioning(video_path: str | Path, max_frames: int = 5):
    """
    Demonstrate video captioning.
    
    Args:
        video_path: Path to video file
        max_frames: Maximum frames to caption
    """
    video_path = Path(video_path)
    
    if not video_path.exists():
        print(f"Error: Video not found: {video_path}")
        return
    
    print("=" * 60)
    print("VIDEO CAPTIONING DEMO")
    print("=" * 60)
    print(f"\nVideo: {video_path.name}")
    
    # Initialize extractor
    print("\n[1] Initializing VideoExtractor...")
    start = time.time()
    extractor = VideoExtractor(
        max_frames=max_frames,
        frame_interval=30,  # Every 30 frames (1s at 30fps)
        device="auto"  # Use GPU if available (auto-detect)
    )
    init_time = time.time() - start
    print(f"    Initialized in {init_time:.2f}s")
    
    # Get video info
    print("\n[2] Video Information:")
    info = extractor.get_video_info(video_path)
    print(f"    Duration: {info.get('duration_seconds', 0):.1f} seconds")
    print(f"    Resolution: {info.get('resolution', 'unknown')}")
    print(f"    FPS: {info.get('fps', 0):.1f}")
    print(f"    Total Frames: {info.get('total_frames', 0)}")
    
    # Generate captions
    print(f"\n[3] Generating Captions (max {max_frames} frames)...")
    start = time.time()
    result = extractor.analyze(video_path)
    analysis_time = time.time() - start
    
    print(f"    Analyzed in {analysis_time:.2f}s")
    
    # Display captions
    print("\n" + "=" * 60)
    print("GENERATED CAPTIONS")
    print("=" * 60)
    
    for caption in result.captions:
        time_str = format_time(caption.timestamp_seconds)
        print(f"\n{time_str} {caption.caption}")
        
        if caption.detected_objects:
            objects = ", ".join([f"{obj['label']} ({obj['confidence']:.0%})" 
                               for obj in caption.detected_objects[:5]])
            print(f"        Objects: {objects}")
    
    # Display extracted entities
    if result.entities:
        print("\n" + "=" * 60)
        print("EXTRACTED ENTITIES")
        print("=" * 60)
        
        for entity in result.entities[:10]:
            print(f"  - {entity.label} ({entity.type}) "
                  f"[confidence: {entity.confidence:.2f}]")
    
    # Display relations
    if result.relations:
        print("\n" + "=" * 60)
        print("DETECTED RELATIONS")
        print("=" * 60)
        
        for rel in result.relations[:5]:
            print(f"  - {rel.source} --[{rel.label}]--> {rel.target}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Frames analyzed: {len(result.captions)}")
    print(f"  Entities found: {len(result.entities)}")
    print(f"  Relations found: {len(result.relations)}")
    print(f"  Processing time: {analysis_time:.2f}s")
    print(f"  Time per frame: {analysis_time/max(len(result.captions), 1):.2f}s")
    
    return result


def demo_caption_only(video_path: str | Path):
    """
    Demo quick caption generation (no object detection).
    """
    video_path = Path(video_path)
    
    print("\n" + "=" * 60)
    print("QUICK CAPTIONING (No Object Detection)")
    print("=" * 60)
    
    extractor = VideoExtractor(max_frames=3)
    
    print("\nGenerating captions...")
    start = time.time()
    captions = extractor.generate_captions(video_path)
    elapsed = time.time() - start
    
    print(f"\nCompleted in {elapsed:.2f}s:\n")
    
    for caption in captions:
        time_str = format_time(caption.timestamp_seconds)
        print(f"{time_str} {caption.caption}")
    
    return captions


if __name__ == "__main__":
    # Find sample videos
    sample_dir = Path(__file__).parent / "data" / "samples" / "video"
    
    if sample_dir.exists():
        videos = list(sample_dir.glob("*.mp4"))
        
        if videos:
            print(f"Found {len(videos)} sample video(s)\n")
            
            # Demo with first video
            video = videos[0]
            
            # Quick caption demo first
            demo_caption_only(video)
            
            # Full analysis
            print("\n")
            demo_video_captioning(video, max_frames=3)
        else:
            print("No MP4 files found in data/samples/video/")
    else:
        print(f"Sample directory not found: {sample_dir}")
        print("\nUsage: python demo_video_captioning.py <video_path>")
        
        if len(sys.argv) > 1:
            demo_video_captioning(sys.argv[1])
