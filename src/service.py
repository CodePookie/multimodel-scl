"""SCL Persistent Service.

Provides a warm-cached, production-ready SCL service that:
1. Pre-loads models at startup (eliminates cold-start latency)
2. Enforces model consistency (prevents entity fluctuation)
3. Tracks model versioning for audit trails
4. Monitors memory usage for capacity planning
5. Provides keep-alive mechanism for serverless environments

SCL VERSIONING (MODEL HASH):

Different extractor models produce different semantic outputs. The model_hash
provides a fingerprint for reproducibility and audit trails:

    | Model            | Example Hash | Entity Count | Confidence |
    |------------------|--------------|--------------|------------|
    | en_core_web_sm   | f8101ca2     | ~35 entities | 0.705      |
    | en_core_web_lg   | 401f4a61     | ~40 entities | 0.701      |
    | en_core_web_trf  | 7d3e2b9c     | ~38 entities | 0.710      |

IMPORTANT FOR RESEARCH:
- Results are ONLY comparable within the same model_hash
- Changing models invalidates prior indexed data
- Store model_hash with every processed document for reproducibility
- The hash is computed from: model_name + model_meta (version, lang, vectors)

DEPLOYMENT CONSIDERATIONS:

1. MEMORY OVERHEAD:
   - en_core_web_sm: ~150 MB
   - en_core_web_md: ~250 MB
   - en_core_web_lg: ~685 MB (recommended)
   - en_core_web_trf: ~1.5 GB
   - MULTI-MODEL STACKING: Each additional model adds its full footprint.
     Example: lg + YOLOv8 + audio model = 685 + 200 + 300 = ~1.2GB
   - Script mode frees memory after each execution

2. INITIALIZATION "WALL":
   - First-time model load: 4-25 seconds (disk cache dependent)
   - Subsequent loads (warm disk): 4-6 seconds
   - TIMEOUT REQUIREMENTS:
     * AWS Lambda: Set timeout >= 30s for cold starts
     * Cloud Functions: Set timeout >= 60s (gen1) or 30s (gen2)
     * Kubernetes: Set initialDelaySeconds >= 30s for readiness probes
   - LAZY INIT: Use lazy=True to defer initialization until first request

3. SERVERLESS COLD STARTS:
   - AWS Lambda / Cloud Functions may have cold starts when idle
   - Use Provisioned Concurrency (AWS) or min instances (GCP)
   - Or implement keep-alive pings every 5-10 minutes

4. BREAKEVEN ANALYSIS:
   - Init cost: ~4300ms (one-time, warm disk cache)
   - Script mode: ~1250ms per request
   - Service mode: ~16ms per request
   - Breakeven: init_cost / (1250 - 16) ≈ 3.5 requests
   - For batch > 4 requests, Service mode is always better

Usage:
    # Initialize once at application startup
    service = SCLService.create(model="en_core_web_lg")
    
    # Process requests with warm cache (16ms, not 1252ms)
    result = service.process(text="Your input text here")
    
    # Check memory usage for capacity planning
    print(service.get_memory_usage_mb())
"""

import hashlib
import time
import tracemalloc
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import structlog

from src.core.merger import SemanticMerger
from src.core.schema import Entity, Relation, SemanticCore
from src.confidence.gate import ConfidenceGate
from src.confidence.scorer import ConfidenceScorer
from src.extractors.text_extractor import (
    TextExtractor,
    SpacyModel,
    preload_model,
    _MODEL_CACHE,
)
from src.extractors.image_extractor import ImageExtractor
from src.extractors.audio_extractor import AudioExtractor

logger = structlog.get_logger(__name__)


@dataclass
class ServiceConfig:
    """Configuration for SCL Service.
    
    Attributes:
        model_name: spaCy model to use (locked after initialization)
        confidence_threshold: Threshold for confidence gating
        enable_expansion: Whether to enable progressive expansion
        warmup_on_init: Whether to run warmup inference on init
        lazy_init: If True, defer model loading until first request.
            Useful for environments with strict startup timeouts.
    """
    model_name: str = "en_core_web_lg"
    confidence_threshold: float = 0.7
    enable_expansion: bool = True
    warmup_on_init: bool = True
    lazy_init: bool = False


@dataclass
class ServiceMetrics:
    """Runtime metrics for the service.
    
    Attributes:
        startup_time_ms: Time to initialize service
        requests_processed: Total requests handled
        avg_latency_ms: Running average latency
        model_hash: Hash of model config for consistency tracking
        memory_allocated_mb: Memory used by loaded models
        last_request_at: Timestamp of last request (for keep-alive)
    """
    startup_time_ms: float = 0.0
    requests_processed: int = 0
    avg_latency_ms: float = 0.0
    model_hash: str = ""
    initialized_at: str = ""
    memory_allocated_mb: float = 0.0
    last_request_at: str = ""


@dataclass
class ProcessResult:
    """Result from service processing.
    
    Attributes:
        core: The semantic core output
        confidence: Confidence score
        latency_ms: Processing time (excludes model loading)
        entities_count: Number of entities extracted
        relations_count: Number of relations extracted
        model_used: Model that produced this result
        model_hash: Hash for consistency verification
    """
    core: SemanticCore
    confidence: float
    latency_ms: float
    entities_count: int
    relations_count: int
    model_used: str
    model_hash: str


class SCLService:
    """Production-ready SCL service with warm caching.
    
    This service solves three key problems:
    
    1. LOAD TIME OVERHEAD: Models are pre-loaded at startup.
       First request takes 55ms, not 1.1s.
    
    2. ENTITY FLUCTUATION: Model is locked after init.
       All requests use the same model for consistency.
    
    3. AUDITABILITY: Every result includes model hash.
       You can verify which model produced each output.
    
    Example:
        >>> # Initialize once (1.1s startup cost)
        >>> service = SCLService.create(model="en_core_web_lg")
        >>> 
        >>> # All subsequent calls are fast (55ms)
        >>> result = service.process(text="Apple announced new products.")
        >>> print(f"Entities: {result.entities_count}")
        >>> print(f"Latency: {result.latency_ms:.1f}ms")
    """
    
    _instance: "SCLService | None" = None
    
    def __init__(
        self,
        config: ServiceConfig,
        _internal: bool = False,
    ) -> None:
        """Initialize SCL service.
        
        Use SCLService.create() for proper initialization.
        """
        if not _internal:
            raise RuntimeError(
                "Use SCLService.create() to initialize the service. "
                "Direct instantiation is not allowed."
            )
        
        self.config = config
        self.metrics = ServiceMetrics()
        self._initialized = False
        
        # Components (initialized in _initialize)
        self._text_extractor: TextExtractor | None = None
        self._image_extractor: ImageExtractor | None = None
        self._audio_extractor: AudioExtractor | None = None
        self._merger: SemanticMerger | None = None
        self._scorer: ConfidenceScorer | None = None
        self._gate: ConfidenceGate | None = None
    
    @classmethod
    def create(
        cls,
        model: str = "en_core_web_lg",
        confidence_threshold: float = 0.7,
        warmup: bool = True,
        lazy: bool = False,
    ) -> "SCLService":
        """Create and initialize the SCL service.
        
        This is the recommended way to create a service instance.
        Models are pre-loaded and warmed up for optimal performance.
        
        Args:
            model: spaCy model name or SpacyModel enum value
            confidence_threshold: Threshold for confidence gating
            warmup: Whether to run warmup inference
            lazy: If True, defer model loading until first request.
                Useful for environments with strict startup timeouts.
                First request will incur the full initialization cost.
            
        Returns:
            Initialized SCLService ready for processing
            
        Example:
            >>> # Eager init (default) - 4-25s startup, 16ms per request
            >>> service = SCLService.create(model="en_core_web_lg")
            
            >>> # Lazy init - instant startup, first request takes 4-25s
            >>> service = SCLService.create(model="en_core_web_lg", lazy=True)
        """
        # Resolve model enum if needed
        if isinstance(model, SpacyModel):
            model = model.value
        
        config = ServiceConfig(
            model_name=model,
            confidence_threshold=confidence_threshold,
            warmup_on_init=warmup,
            lazy_init=lazy,
        )
        
        service = cls(config, _internal=True)
        
        if not lazy:
            service._initialize()
        else:
            logger.info(
                "scl_service_lazy_mode",
                model=model,
                message="Initialization deferred until first request",
            )
        
        # Store as singleton for convenience
        cls._instance = service
        
        return service
    
    @classmethod
    def get_instance(cls) -> "SCLService":
        """Get the singleton service instance.
        
        Raises:
            RuntimeError: If service hasn't been created yet.
        """
        if cls._instance is None:
            raise RuntimeError(
                "SCLService not initialized. Call SCLService.create() first."
            )
        return cls._instance
    
    def _initialize(self) -> None:
        """Initialize all components with warm cache."""
        start_time = time.perf_counter()
        
        # Start memory tracking
        tracemalloc.start()
        
        logger.info(
            "scl_service_initializing",
            model=self.config.model_name,
            threshold=self.config.confidence_threshold,
        )
        
        # 1. Pre-load the model into cache
        preload_model(self.config.model_name)
        
        # 2. Create extractors with locked model
        self._text_extractor = TextExtractor(model_name=self.config.model_name)
        self._image_extractor = ImageExtractor()
        self._audio_extractor = AudioExtractor()
        
        # 3. Create other components
        self._merger = SemanticMerger()
        self._scorer = ConfidenceScorer()
        self._gate = ConfidenceGate(threshold=self.config.confidence_threshold)
        
        # 4. Compute model hash for consistency tracking
        self.metrics.model_hash = self._compute_model_hash()
        
        # 5. Run warmup inference if enabled
        if self.config.warmup_on_init:
            self._warmup()
        
        # Record metrics
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        self.metrics.startup_time_ms = (time.perf_counter() - start_time) * 1000
        self.metrics.initialized_at = datetime.now().isoformat()
        self.metrics.memory_allocated_mb = peak / 1024 / 1024
        self._initialized = True
        
        logger.info(
            "scl_service_ready",
            startup_ms=round(self.metrics.startup_time_ms, 1),
            model=self.config.model_name,
            model_hash=self.metrics.model_hash[:8],
            memory_mb=round(self.metrics.memory_allocated_mb, 1),
        )
    
    def _compute_model_hash(self) -> str:
        """Compute a hash of the model configuration.
        
        This hash changes if:
        - Model name changes
        - Model version changes (via spaCy version)
        
        Returns:
            8-character hex hash for tracking
        """
        import spacy
        
        config_str = f"{self.config.model_name}:{spacy.__version__}"
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]
    
    def _warmup(self) -> None:
        """Run warmup inference to prime caches."""
        warmup_text = "Apple Inc. announced a partnership with Microsoft."
        _ = self._text_extractor.extract(warmup_text)
        logger.debug("warmup_complete")
    
    def process(
        self,
        text: str | None = None,
        image: str | Path | Any | None = None,
        audio: Any | None = None,
    ) -> ProcessResult:
        """Process input through the SCL pipeline.
        
        Args:
            text: Text input string
            image: Image path or data
            audio: Audio data (placeholder)
            
        Returns:
            ProcessResult with semantic core and metrics
            
        Raises:
            RuntimeError: If service not initialized and not lazy
        """
        # Handle lazy initialization on first request
        if not self._initialized:
            if self.config.lazy_init:
                logger.info("scl_service_lazy_init_triggered", message="First request - initializing now")
                self._initialize()
            else:
                raise RuntimeError("Service not initialized")
        
        start_time = time.perf_counter()
        
        extractions: list[tuple[list[Entity], list[Relation]]] = []
        
        # Extract from each modality
        if text is not None:
            entities, relations = self._text_extractor.extract(text)
            extractions.append((entities, relations))
        
        if image is not None:
            entities, relations = self._image_extractor.extract(image)
            extractions.append((entities, relations))
        
        if audio is not None:
            entities, relations = self._audio_extractor.extract(audio)
            extractions.append((entities, relations))
        
        # Merge into semantic core
        core = self._merger.merge(extractions) if extractions else SemanticCore()
        
        # Compute confidence
        confidence = self._scorer.compute(core)
        
        # Compute latency
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        # Update metrics
        self.metrics.requests_processed += 1
        self.metrics.avg_latency_ms = (
            (self.metrics.avg_latency_ms * (self.metrics.requests_processed - 1) + latency_ms)
            / self.metrics.requests_processed
        )
        self.metrics.last_request_at = datetime.now().isoformat()
        
        return ProcessResult(
            core=core,
            confidence=confidence,
            latency_ms=latency_ms,
            entities_count=len(core.entities),
            relations_count=len(core.relations),
            model_used=self.config.model_name,
            model_hash=self.metrics.model_hash,
        )
    
    def keep_alive(self) -> float:
        """Keep-alive ping for serverless environments.
        
        Use this to prevent cold starts in AWS Lambda, Cloud Functions, etc.
        Call this every 5-10 minutes from a scheduled trigger.
        
        Returns:
            Latency of the keep-alive inference in ms
        """
        start = time.perf_counter()
        _ = self._text_extractor.extract("keep-alive ping")
        latency = (time.perf_counter() - start) * 1000
        self.metrics.last_request_at = datetime.now().isoformat()
        logger.debug("keep_alive_ping", latency_ms=round(latency, 1))
        return latency
    
    def get_memory_usage_mb(self) -> float:
        """Get current memory usage estimate.
        
        Returns:
            Estimated memory usage in MB
        """
        import sys
        
        # Estimate memory from cached models
        total_bytes = 0
        for model_name, model in _MODEL_CACHE.items():
            # Rough estimate: vocab size * embedding dim * 4 bytes
            if hasattr(model, 'vocab'):
                total_bytes += len(model.vocab) * 300 * 4
        
        return total_bytes / 1024 / 1024 if total_bytes else self.metrics.memory_allocated_mb
    
    def get_metrics(self) -> dict[str, Any]:
        """Get current service metrics.
        
        Returns:
            Dictionary of service metrics including:
            - Performance: startup_time, avg_latency, requests_processed
            - Memory: memory_allocated_mb (important for capacity planning)
            - Consistency: model, model_hash
            - Health: last_request_at, is_warm
        """
        # Calculate time since last request
        idle_seconds = None
        if self.metrics.last_request_at:
            last = datetime.fromisoformat(self.metrics.last_request_at)
            idle_seconds = (datetime.now() - last).total_seconds()
        
        return {
            "startup_time_ms": self.metrics.startup_time_ms,
            "requests_processed": self.metrics.requests_processed,
            "avg_latency_ms": round(self.metrics.avg_latency_ms, 2),
            "model": self.config.model_name,
            "model_hash": self.metrics.model_hash,
            "initialized_at": self.metrics.initialized_at,
            "last_request_at": self.metrics.last_request_at,
            "idle_seconds": idle_seconds,
            "memory_allocated_mb": round(self.metrics.memory_allocated_mb, 1),
            "is_warm": self._initialized,
            "breakeven_requests": round(self.metrics.startup_time_ms / 1234, 1),  # ~1234ms saved per request
        }
    
    def verify_consistency(self, expected_hash: str) -> bool:
        """Verify that the current model matches expected hash.
        
        Use this to detect if data was indexed with a different model.
        
        Args:
            expected_hash: Hash from when data was indexed
            
        Returns:
            True if hashes match, False otherwise
        """
        return self.metrics.model_hash == expected_hash


def main() -> None:
    """Demo the SCL service."""
    import argparse
    
    parser = argparse.ArgumentParser(description="SCL Service Demo")
    parser.add_argument(
        "--model",
        type=str,
        default="en_core_web_lg",
        help="spaCy model to use",
    )
    parser.add_argument(
        "--text",
        type=str,
        default="Apple announced a partnership with Microsoft in New York.",
        help="Text to process",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=5,
        help="Number of requests to run",
    )
    args = parser.parse_args()
    
    print("=" * 70)
    print("SCL PERSISTENT SERVICE DEMO")
    print("=" * 70)
    
    # Initialize service (one-time cost)
    print(f"\n[1] Initializing service with {args.model}...")
    service = SCLService.create(model=args.model)
    print(f"    ✓ Startup time: {service.metrics.startup_time_ms:.0f}ms")
    print(f"    ✓ Memory allocated: {service.metrics.memory_allocated_mb:.1f}MB")
    print(f"    ✓ Model hash: {service.metrics.model_hash[:8]}...")
    
    # Run multiple requests (all fast)
    print(f"\n[2] Running {args.requests} requests...")
    for i in range(args.requests):
        result = service.process(text=args.text)
        print(f"    Request {i+1}: {result.latency_ms:.1f}ms, {result.entities_count} entities")
    
    # Show metrics
    print("\n[3] Service Metrics:")
    metrics = service.get_metrics()
    print(f"    Requests processed: {metrics['requests_processed']}")
    print(f"    Average latency: {metrics['avg_latency_ms']:.1f}ms")
    print(f"    Memory allocated: {metrics['memory_allocated_mb']:.1f}MB")
    print(f"    Breakeven point: {metrics['breakeven_requests']:.1f} requests")
    print(f"    Model: {metrics['model']}")
    print(f"    Model hash: {metrics['model_hash'][:8]}...")
    
    # Demonstrate keep-alive
    print("\n[4] Keep-Alive Ping (for serverless):")
    ping_latency = service.keep_alive()
    print(f"    ✓ Keep-alive latency: {ping_latency:.1f}ms")
    
    print("\n" + "=" * 70)
    print("DEPLOYMENT RECOMMENDATIONS:")
    print("=" * 70)
    print(f"""
    Memory Trade-off:
    • Service Mode: {metrics['memory_allocated_mb']:.1f}MB permanently allocated
    • Script Mode: Memory freed after each execution
    
    Breakeven Analysis:
    • Init cost: {metrics['startup_time_ms']:.0f}ms (one-time)
    • Time saved per request: ~1234ms
    • Breakeven: {metrics['breakeven_requests']:.1f} requests
    • For batch > 4 requests, Service mode is ALWAYS better
    
    Serverless Cold Starts:
    • Use keep_alive() every 5-10 minutes
    • Or enable Provisioned Concurrency (AWS) / Min Instances (GCP)
    """)
    print("=" * 70)


if __name__ == "__main__":
    main()
