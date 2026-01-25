"""Advanced Video Semantic Extractor with Captioning.

Extracts semantic content from videos using:
1. Object Detection (YOLO-World) - Detect objects in frames
2. Video Captioning (BLIP-2) - Generate natural language descriptions
3. Entity Extraction (spaCy) - Extract entities from captions

Features:
- Multi-frame sampling with configurable intervals
- Caption generation for video understanding
- Object detection for entity extraction
- Temporal aggregation across frames
- Combined semantic output

Requirements:
- OpenCV: pip install opencv-python
- Transformers: pip install transformers accelerate torch
- YOLO: pip install ultralytics (included)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
import time
import tempfile
import os

import structlog
import numpy as np

from src.core.schema import Entity, Relation
from src.extractors.base import BaseExtractor

logger = structlog.get_logger(__name__)

# ============================================================================
# Check for available components
# ============================================================================

# Check for OpenCV
try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False
    cv2 = None

# Check for BLIP-2 / Transformers
try:
    from transformers import BlipProcessor, BlipForConditionalGeneration
    from PIL import Image
    BLIP_AVAILABLE = True
except ImportError:
    BLIP_AVAILABLE = False
    BlipProcessor = None
    BlipForConditionalGeneration = None
    Image = None

# Check for YOLO
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    YOLO = None

# Supported video formats
SUPPORTED_VIDEO_FORMATS = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv'}


@dataclass
class VideoCaption:
    """A caption for a video frame or segment.
    
    Attributes:
        frame_index: Frame number in the video
        timestamp_seconds: Time position in seconds
        caption: Generated text description
        confidence: Caption confidence score
        detected_objects: Objects detected in the frame
    """
    frame_index: int
    timestamp_seconds: float
    caption: str
    confidence: float = 0.9
    detected_objects: list[dict] = field(default_factory=list)


@dataclass
class VideoAnalysisResult:
    """Complete video analysis result.
    
    Attributes:
        captions: List of frame captions
        entities: Extracted entities from captions + detection
        relations: Relations between entities
        duration_seconds: Video duration
        frame_count: Total frames processed
        processing_time_ms: Time to process
    """
    captions: list[VideoCaption] = field(default_factory=list)
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    duration_seconds: float = 0.0
    frame_count: int = 0
    processing_time_ms: float = 0.0


class VideoExtractor(BaseExtractor):
    """Advanced video semantic extractor with captioning and detection.

    Combines multiple approaches for comprehensive video understanding:
    1. BLIP-2 captioning - Generates natural language descriptions
    2. YOLO-World detection - Detects objects with custom classes
    3. spaCy NER - Extracts entities from captions

    Example:
        >>> extractor = VideoExtractor()
        >>> result = extractor.analyze("family_video.mp4")
        >>> for caption in result.captions:
        ...     print(f"[{caption.timestamp_seconds:.1f}s] {caption.caption}")
        
        >>> # Get entities from video
        >>> entities, relations = extractor.extract("sports_video.mp4")
    """

    # BLIP model variants
    BLIP_MODELS = [
        "Salesforce/blip-image-captioning-base",      # Fast, good quality
        "Salesforce/blip-image-captioning-large",     # Better quality, slower
    ]

    # Default classes for YOLO-World detection
    DEFAULT_CLASSES = [
        # People
        "person", "man", "woman", "child", "baby", "boy", "girl",
        # Sports
        "basketball", "football", "soccer ball", "tennis racket", "baseball bat",
        "sports ball", "player", "athlete", "referee",
        # Vehicles
        "car", "truck", "bus", "motorcycle", "bicycle", "race car",
        # Animals
        "horse", "dog", "cat", "bird",
        # Objects
        "chair", "table", "tv", "microphone", "podium", "stage",
        # Food & Kitchen
        "cup", "bowl", "plate", "pan", "pot", "egg", "food",
        # Nature
        "grass", "field", "road", "track", "court",
    ]

    def __init__(
        self,
        model_name: str = "blip+yolo",
        blip_model: str = "Salesforce/blip-image-captioning-base",
        yolo_model: str = "yolov8x-worldv2.pt",
        frame_interval: int = 30,
        max_frames: int = 10,
        enable_captioning: bool = True,
        enable_detection: bool = True,
        custom_classes: list[str] | None = None,
        device: str = "auto",
    ) -> None:
        """Initialize the video extractor.

        Args:
            model_name: Model identifier for logging
            blip_model: BLIP model for captioning
            yolo_model: YOLO model for detection
            frame_interval: Process every Nth frame
            max_frames: Maximum frames to process
            enable_captioning: Enable BLIP captioning
            enable_detection: Enable YOLO detection
            custom_classes: Custom YOLO classes (default: 40 common classes)
            device: Device for inference ("auto", "cuda", "cpu")
        """
        super().__init__(modality="video", model_name=model_name)
        
        self.blip_model_name = blip_model
        self.yolo_model_name = yolo_model
        self.frame_interval = frame_interval
        self.max_frames = max_frames
        self.enable_captioning = enable_captioning and BLIP_AVAILABLE
        self.enable_detection = enable_detection and YOLO_AVAILABLE
        self.custom_classes = custom_classes or self.DEFAULT_CLASSES
        
        # Determine device
        if device == "auto":
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"
        else:
            self.device = device
        
        # Lazy-loaded models
        self._blip_processor = None
        self._blip_model = None
        self._yolo_model = None
        self._text_extractor = None
        
        logger.info(
            "video_extractor_initialized",
            blip_available=BLIP_AVAILABLE,
            yolo_available=YOLO_AVAILABLE,
            opencv_available=OPENCV_AVAILABLE,
            device=self.device,
            frame_interval=frame_interval,
            max_frames=max_frames,
        )
    
    # ========================================================================
    # Lazy Initialization
    # ========================================================================
    
    def _init_blip(self):
        """Lazy-initialize BLIP model for captioning."""
        if self._blip_model is None and BLIP_AVAILABLE:
            logger.info("loading_blip_model", model=self.blip_model_name)
            start = time.perf_counter()
            
            self._blip_processor = BlipProcessor.from_pretrained(self.blip_model_name)
            self._blip_model = BlipForConditionalGeneration.from_pretrained(
                self.blip_model_name
            )
            
            if self.device == "cuda":
                self._blip_model = self._blip_model.to("cuda")
            
            elapsed = (time.perf_counter() - start) * 1000
            logger.info("blip_model_loaded", model=self.blip_model_name, time_ms=elapsed)
        
        return self._blip_model, self._blip_processor
    
    def _init_yolo(self):
        """Lazy-initialize YOLO model for detection."""
        if self._yolo_model is None and YOLO_AVAILABLE:
            logger.info("loading_yolo_model", model=self.yolo_model_name)
            start = time.perf_counter()
            
            self._yolo_model = YOLO(self.yolo_model_name)
            
            # Set custom classes for YOLO-World
            if "world" in self.yolo_model_name.lower():
                self._yolo_model.set_classes(self.custom_classes)
            
            elapsed = (time.perf_counter() - start) * 1000
            logger.info("yolo_model_loaded", model=self.yolo_model_name, time_ms=elapsed)
        
        return self._yolo_model
    
    def _init_text_extractor(self):
        """Lazy-initialize text extractor for caption entity extraction."""
        if self._text_extractor is None:
            from src.extractors.text_extractor import TextExtractor
            self._text_extractor = TextExtractor(model_name="en_core_web_sm")
            logger.debug("text_extractor_initialized_for_video")
        return self._text_extractor
    
    # ========================================================================
    # Video Processing
    # ========================================================================
    
    def _extract_frames(self, video_path: Path) -> list[tuple[int, float, np.ndarray]]:
        """Extract frames from video at specified intervals.
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of (frame_index, timestamp_seconds, frame_array) tuples
        """
        if not OPENCV_AVAILABLE:
            logger.error("opencv_not_available")
            return []
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error("video_open_failed", path=str(video_path))
            return []
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        frames = []
        frame_idx = 0
        
        while len(frames) < self.max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if not ret:
                break
            
            timestamp = frame_idx / fps if fps > 0 else 0
            frames.append((frame_idx, timestamp, frame))
            
            frame_idx += self.frame_interval
            
            if frame_idx >= total_frames:
                break
        
        cap.release()
        
        logger.debug(
            "frames_extracted",
            video=video_path.name,
            count=len(frames),
            total_frames=total_frames,
            fps=fps,
        )
        
        return frames
    
    def _caption_frame(self, frame: np.ndarray) -> str:
        """Generate caption for a single frame using BLIP.
        
        Args:
            frame: BGR frame array from OpenCV
            
        Returns:
            Generated caption text
        """
        if not self.enable_captioning:
            return ""
        
        model, processor = self._init_blip()
        if model is None:
            return ""
        
        # Convert BGR to RGB and to PIL Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        
        # Generate caption
        inputs = processor(pil_image, return_tensors="pt")
        if self.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        
        out = model.generate(**inputs, max_new_tokens=50)
        caption = processor.decode(out[0], skip_special_tokens=True)
        
        return caption
    
    def _detect_objects(self, frame: np.ndarray) -> list[dict]:
        """Detect objects in a single frame using YOLO.
        
        Args:
            frame: BGR frame array from OpenCV
            
        Returns:
            List of detection dicts with label, confidence, bbox
        """
        if not self.enable_detection:
            return []
        
        model = self._init_yolo()
        if model is None:
            return []
        
        results = model(frame, verbose=False)
        
        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = r.names[cls_id]
                bbox = box.xyxy[0].tolist()
                
                detections.append({
                    "label": label,
                    "confidence": conf,
                    "bbox": bbox,
                })
        
        return detections
    
    # ========================================================================
    # Public API
    # ========================================================================
    
    def analyze(self, video_path: str | Path) -> VideoAnalysisResult:
        """Perform comprehensive video analysis with captioning and detection.
        
        Args:
            video_path: Path to video file
            
        Returns:
            VideoAnalysisResult with captions, entities, and metadata
        """
        video_path = Path(video_path)
        
        if not video_path.exists():
            logger.error("video_not_found", path=str(video_path))
            return VideoAnalysisResult()
        
        if video_path.suffix.lower() not in SUPPORTED_VIDEO_FORMATS:
            logger.warning("unsupported_video_format", format=video_path.suffix)
            return VideoAnalysisResult()
        
        start = time.perf_counter()
        
        # Extract frames
        frames = self._extract_frames(video_path)
        if not frames:
            return VideoAnalysisResult()
        
        # Process each frame
        captions = []
        all_detections = []
        all_caption_entities = []
        
        for frame_idx, timestamp, frame in frames:
            # Detect objects first (if enabled)
            frame_detections = []
            if self.enable_detection:
                frame_detections = self._detect_objects(frame)
                for det in frame_detections:
                    det["frame_index"] = frame_idx
                    det["timestamp"] = timestamp
                all_detections.append(frame_detections)
            
            # Generate caption
            if self.enable_captioning:
                caption_text = self._caption_frame(frame)
                if caption_text:
                    captions.append(VideoCaption(
                        frame_index=frame_idx,
                        timestamp_seconds=timestamp,
                        caption=caption_text,
                        confidence=0.9,
                        detected_objects=frame_detections,
                    ))
                    
                    # Extract entities from caption
                    text_extractor = self._init_text_extractor()
                    caption_entities, _ = text_extractor.extract(caption_text)
                    for e in caption_entities:
                        e.attributes = e.attributes or {}
                        e.attributes["from_caption"] = True
                        e.attributes["frame_index"] = frame_idx
                        e.attributes["timestamp"] = timestamp
                    all_caption_entities.extend(caption_entities)
        
        # Convert detections to entities
        detection_entities = self._detections_to_entities(all_detections)
        
        # Merge and deduplicate entities
        all_entities = self._merge_entities(all_caption_entities, detection_entities)
        
        # Get video duration
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = total_frames / fps if fps > 0 else 0
        cap.release()
        
        elapsed = (time.perf_counter() - start) * 1000
        
        result = VideoAnalysisResult(
            captions=captions,
            entities=all_entities,
            relations=[],  # Future: temporal relations
            duration_seconds=duration,
            frame_count=len(frames),
            processing_time_ms=elapsed,
        )
        
        logger.info(
            "video_analysis_complete",
            video=video_path.name,
            captions=len(captions),
            entities=len(all_entities),
            duration=duration,
            time_ms=elapsed,
        )
        
        return result
    
    def _detections_to_entities(self, all_detections: list[list[dict]]) -> list[Entity]:
        """Convert YOLO detections to entities with aggregation.
        
        Args:
            all_detections: List of detection lists (per frame)
            
        Returns:
            Aggregated and deduplicated entities
        """
        # Aggregate detections by label
        label_counts = {}
        label_max_conf = {}
        
        for frame_dets in all_detections:
            for det in frame_dets:
                label = det["label"]
                conf = det["confidence"]
                
                if label not in label_counts:
                    label_counts[label] = 0
                    label_max_conf[label] = 0
                
                label_counts[label] += 1
                label_max_conf[label] = max(label_max_conf[label], conf)
        
        entities = []
        for i, (label, count) in enumerate(label_counts.items()):
            entity = Entity(
                id=f"video_det_{i}",
                label=label,
                type="OBJECT",
                source_modality="video",
                confidence=label_max_conf[label],
                attributes={
                    "detection_count": count,
                    "from_detection": True,
                },
            )
            entities.append(entity)
        
        return entities
    
    def _merge_entities(
        self, 
        caption_entities: list[Entity], 
        detection_entities: list[Entity]
    ) -> list[Entity]:
        """Merge entities from captions and detections.
        
        Args:
            caption_entities: Entities from caption NER
            detection_entities: Entities from YOLO detection
            
        Returns:
            Merged and deduplicated entity list
        """
        # Combine all entities
        all_entities = []
        seen_labels = set()
        
        # Prioritize detection entities (higher confidence)
        for e in detection_entities:
            label_lower = e.label.lower()
            if label_lower not in seen_labels:
                e.source_modality = "video"
                all_entities.append(e)
                seen_labels.add(label_lower)
        
        # Add caption entities not already detected
        for e in caption_entities:
            label_lower = e.label.lower()
            if label_lower not in seen_labels:
                e.id = f"video_cap_{len(all_entities)}"
                e.source_modality = "video"
                all_entities.append(e)
                seen_labels.add(label_lower)
        
        return all_entities
    
    def generate_captions(self, video_path: str | Path) -> list[VideoCaption]:
        """Generate captions for video frames.
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of VideoCaption objects
        """
        result = self.analyze(video_path)
        return result.captions
    
    def extract_entities(self, data: Any) -> list[Entity]:
        """Extract entities from video (BaseExtractor interface).
        
        Args:
            data: Path to video file
            
        Returns:
            List of entities from video
        """
        if data is None:
            return []
        
        video_path = Path(data) if isinstance(data, str) else data
        if not isinstance(video_path, Path) or not video_path.exists():
            return []
        
        result = self.analyze(video_path)
        return result.entities
    
    def extract_relations(self, data: Any, entities: list[Entity]) -> list[Relation]:
        """Extract relations from video (BaseExtractor interface).
        
        Currently returns empty list. Future: temporal relations.
        
        Args:
            data: Video data
            entities: Previously extracted entities
            
        Returns:
            Empty list (temporal relations not yet implemented)
        """
        return []
    
    # ========================================================================
    # Utility Methods
    # ========================================================================
    
    def get_video_info(self, video_path: str | Path) -> dict:
        """Get video file information.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with video metadata
        """
        video_path = Path(video_path)
        
        info = {
            "path": str(video_path),
            "name": video_path.name,
            "format": video_path.suffix.lower(),
            "exists": video_path.exists(),
            "size_bytes": video_path.stat().st_size if video_path.exists() else 0,
        }
        
        if video_path.exists() and OPENCV_AVAILABLE:
            cap = cv2.VideoCapture(str(video_path))
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                info.update({
                    "fps": fps,
                    "total_frames": total_frames,
                    "duration_seconds": total_frames / fps if fps > 0 else 0,
                    "width": width,
                    "height": height,
                    "resolution": f"{width}x{height}",
                })
            cap.release()
        
        return info
    
    @classmethod
    def get_available_components(cls) -> dict[str, bool]:
        """Get availability of video processing components.
        
        Returns:
            Dictionary mapping component name to availability.
        """
        return {
            "opencv": OPENCV_AVAILABLE,
            "blip": BLIP_AVAILABLE,
            "yolo": YOLO_AVAILABLE,
        }
