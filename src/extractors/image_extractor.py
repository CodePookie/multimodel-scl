"""Image semantic extractor using YOLO-World.

Extracts objects, attributes, and spatial relations from images.
Uses YOLO-World for open vocabulary detection - can detect ANY object!
"""

from pathlib import Path
from typing import Any

import numpy as np
import structlog

from src.core.schema import Entity, Relation
from src.extractors.base import BaseExtractor

logger = structlog.get_logger(__name__)

# Default comprehensive class list for general-purpose detection
DEFAULT_CLASSES = [
    # People
    "person", "man", "woman", "child", "baby",
    # Animals
    "dog", "cat", "bird", "horse", "cow", "sheep", "elephant", "bear", "zebra", "giraffe",
    # Vehicles
    "car", "truck", "bus", "motorcycle", "bicycle", "airplane", "boat", "train",
    # Indoor objects
    "chair", "table", "couch", "bed", "desk", "computer", "laptop", "keyboard", "mouse", "monitor",
    "phone", "book", "bottle", "cup", "bowl", "plate", "fork", "knife", "spoon",
    # Outdoor objects
    "tree", "grass", "flower", "bench", "traffic light", "stop sign", "fire hydrant",
    # Sports/Recreation
    "ball", "balloon", "kite", "frisbee", "skateboard", "surfboard", "tennis racket",
    # Lab/Scientific (for research contexts)
    "gloves", "mask", "lab coat", "test tube", "beaker", "microscope", "equipment",
    # Accessories
    "backpack", "umbrella", "handbag", "tie", "suitcase", "glasses",
    # Food
    "apple", "banana", "orange", "pizza", "sandwich", "cake", "donut",
    # Electronics
    "tv", "remote", "clock", "microwave", "oven", "refrigerator",
]


class ImageExtractor(BaseExtractor):
    """Extract semantic elements from images using YOLO-World.

    Uses YOLO-World for open vocabulary detection - not limited to 80 COCO classes.
    Can detect any object you specify in the custom_classes list.

    Model options (accuracy vs speed tradeoff):
        YOLO-World (open vocabulary - detect ANY object):
        - yolov8s-worldv2.pt: Small (fastest) - good for real-time
        - yolov8m-worldv2.pt: Medium (balanced)
        - yolov8l-worldv2.pt: Large (accurate)
        - yolov8x-worldv2.pt: XLarge (most accurate) - DEFAULT

        Standard YOLOv8 (legacy - 80 COCO classes only):
        - yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt

    Example:
        # Default: YOLO-World with comprehensive class list
        >>> extractor = ImageExtractor()
        >>> entities, relations = extractor.extract("image.jpg")
        
        # Custom classes for specific domain
        >>> extractor = ImageExtractor(
        ...     custom_classes=["person", "balloon", "microscope", "test tube"]
        ... )
        >>> entities, relations = extractor.extract("lab_photo.jpg")
    """

    def __init__(
        self, 
        model_name: str = "yolov8x-worldv2.pt", 
        conf_threshold: float = 0.25,
        custom_classes: list[str] | None = None
    ) -> None:
        """Initialize the image extractor.

        Args:
            model_name: YOLO model to load. Defaults to yolov8x-worldv2 (best accuracy).
            conf_threshold: Minimum confidence for detection. Defaults to 0.25.
                Higher values reduce false positives but may miss objects.
            custom_classes: List of custom class names to detect.
                If None, uses DEFAULT_CLASSES (comprehensive list).
                Example: ["person", "balloon", "microscope", "test tube"]
        """
        super().__init__(modality="image", model_name=model_name)
        self._model = None  # Lazy loading
        self.conf_threshold = conf_threshold
        self.custom_classes = custom_classes if custom_classes else DEFAULT_CLASSES
        self._is_world_model = "world" in model_name.lower()

    @property
    def model(self) -> Any:
        """Lazy-load YOLO model on first access."""
        if self._model is None:
            from ultralytics import YOLO

            logger.info("loading_yolo_model", model=self.model_name)
            self._model = YOLO(self.model_name)
            
            # Set custom classes for YOLO-World models
            if self._is_world_model and self.custom_classes:
                self._model.set_classes(self.custom_classes)
                logger.info("yolo_world_classes_set", classes=self.custom_classes)
        return self._model

    def extract_entities(
        self, data: str | Path | np.ndarray
    ) -> list[Entity]:
        """Extract objects from an image.

        Args:
            data: Image path (str/Path) or numpy array.

        Returns:
            List of Entity objects with bounding boxes and confidence.
        """
        # Pass confidence threshold to YOLO
        results = self.model(data, verbose=False, conf=self.conf_threshold)
        entities = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i, box in enumerate(boxes):
                # Extract box coordinates
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                label = result.names[cls_id]
                
                # Skip low-confidence detections (double-check)
                if conf < self.conf_threshold:
                    continue

                entity = Entity(
                    id=f"img_e{len(entities)}",
                    label=label,
                    type="object",
                    source_modality="image",
                    confidence=conf,
                    attributes={
                        "class_id": cls_id,
                        "bbox_xyxy": xyxy.tolist(),
                    },
                    bounding_box=[
                        float(xyxy[0]),
                        float(xyxy[1]),
                        float(xyxy[2] - xyxy[0]),  # width
                        float(xyxy[3] - xyxy[1]),  # height
                    ],
                )
                entities.append(entity)

        logger.debug("extracted_image_entities", count=len(entities))
        return entities

    def extract_relations(
        self, data: str | Path | np.ndarray, entities: list[Entity]
    ) -> list[Relation]:
        """Extract spatial relations between detected objects.

        Derives relations based on bounding box positions:
        - left_of / right_of
        - above / below
        - next_to (overlapping or adjacent)

        Args:
            data: Original image (unused, kept for interface consistency).
            entities: Previously extracted entities with bounding boxes.

        Returns:
            List of spatial Relation objects.
        """
        relations = []

        for i, e1 in enumerate(entities):
            for e2 in entities[i + 1 :]:
                if not e1.bounding_box or not e2.bounding_box:
                    continue

                spatial_rel = self._compute_spatial_relation(
                    e1.bounding_box, e2.bounding_box
                )

                if spatial_rel:
                    relation = Relation(
                        source=e1.id,
                        target=e2.id,
                        type="spatial",
                        label=spatial_rel,
                        confidence=0.9,  # Geometric relations are reliable
                    )
                    relations.append(relation)

        logger.debug("extracted_image_relations", count=len(relations))
        return relations

    def _compute_spatial_relation(
        self, bbox1: list[float], bbox2: list[float]
    ) -> str | None:
        """Compute spatial relation between two bounding boxes.

        Args:
            bbox1: [x, y, width, height] of first box.
            bbox2: [x, y, width, height] of second box.

        Returns:
            Spatial relation label or None if no clear relation.
        """
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2

        # Centers
        cx1, cy1 = x1 + w1 / 2, y1 + h1 / 2
        cx2, cy2 = x2 + w2 / 2, y2 + h2 / 2

        # Determine primary relation
        dx = cx2 - cx1
        dy = cy2 - cy1

        # Check overlap for "next_to"
        iou = self._compute_iou(bbox1, bbox2)
        if iou > 0.1:
            return "overlapping"

        # Determine directional relation
        if abs(dx) > abs(dy):
            return "right_of" if dx > 0 else "left_of"
        else:
            return "below" if dy > 0 else "above"

    def _compute_iou(
        self, bbox1: list[float], bbox2: list[float]
    ) -> float:
        """Compute Intersection over Union of two boxes."""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2

        # Intersection
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)

        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0

        inter_area = (xi2 - xi1) * (yi2 - yi1)
        union_area = w1 * h1 + w2 * h2 - inter_area

        return inter_area / union_area if union_area > 0 else 0.0
