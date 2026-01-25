"""Tests for SCL Service."""

import pytest

from src.service import SCLService, ServiceConfig, ProcessResult


class TestSCLService:
    """Tests for SCLService class."""

    def test_create_service(self) -> None:
        """Test service creation."""
        service = SCLService.create(model="en_core_web_sm", warmup=False)
        assert service is not None
        assert service.config.model_name == "en_core_web_sm"

    def test_service_singleton(self) -> None:
        """Test singleton access."""
        service1 = SCLService.create(model="en_core_web_sm", warmup=False)
        service2 = SCLService.get_instance()
        assert service1 is service2

    def test_process_returns_result(self) -> None:
        """Test processing returns proper result."""
        service = SCLService.create(model="en_core_web_sm", warmup=False)
        result = service.process(text="Apple Inc. is a company.")
        
        assert isinstance(result, ProcessResult)
        assert result.entities_count > 0
        assert result.confidence > 0
        assert result.latency_ms > 0
        assert result.model_used == "en_core_web_sm"
        assert len(result.model_hash) == 16

    def test_warm_cache_performance(self) -> None:
        """Test that warm cache provides consistent performance."""
        service = SCLService.create(model="en_core_web_sm", warmup=True)
        
        # Run multiple requests
        latencies = []
        for _ in range(5):
            result = service.process(text="Microsoft announced new products.")
            latencies.append(result.latency_ms)
        
        # All requests should be fast (< 100ms)
        assert all(lat < 100 for lat in latencies)
        
        # Latencies should be consistent (no outliers from model loading)
        avg = sum(latencies) / len(latencies)
        assert all(abs(lat - avg) < avg for lat in latencies)

    def test_model_hash_consistency(self) -> None:
        """Test that model hash is consistent across requests."""
        service = SCLService.create(model="en_core_web_sm", warmup=False)
        
        result1 = service.process(text="First request.")
        result2 = service.process(text="Second request.")
        
        assert result1.model_hash == result2.model_hash

    def test_verify_consistency(self) -> None:
        """Test consistency verification."""
        service = SCLService.create(model="en_core_web_sm", warmup=False)
        result = service.process(text="Test.")
        
        # Should match
        assert service.verify_consistency(result.model_hash) is True
        
        # Should not match wrong hash
        assert service.verify_consistency("wronghash") is False

    def test_metrics_tracking(self) -> None:
        """Test that metrics are tracked correctly."""
        service = SCLService.create(model="en_core_web_sm", warmup=False)
        
        # Process some requests
        for _ in range(3):
            service.process(text="Test text.")
        
        metrics = service.get_metrics()
        
        assert metrics["requests_processed"] == 3
        assert metrics["avg_latency_ms"] > 0
        assert metrics["is_warm"] is True
        assert "model" in metrics
        assert "model_hash" in metrics
        assert "memory_allocated_mb" in metrics
        assert "breakeven_requests" in metrics
        assert "last_request_at" in metrics

    def test_keep_alive(self) -> None:
        """Test keep-alive functionality for serverless."""
        service = SCLService.create(model="en_core_web_sm", warmup=False)
        
        latency = service.keep_alive()
        
        assert latency > 0
        assert latency < 1000  # Should be fast with warm cache
        assert service.metrics.last_request_at != ""

    def test_memory_tracking(self) -> None:
        """Test memory usage tracking."""
        service = SCLService.create(model="en_core_web_sm", warmup=True)
        
        # Memory should be tracked
        assert service.metrics.memory_allocated_mb > 0
        
        # get_memory_usage_mb should return a value
        mem = service.get_memory_usage_mb()
        assert mem >= 0

    def test_direct_instantiation_blocked(self) -> None:
        """Test that direct instantiation is blocked."""
        config = ServiceConfig()
        
        with pytest.raises(RuntimeError, match="Use SCLService.create"):
            SCLService(config)

    def test_get_instance_without_create_fails(self) -> None:
        """Test that get_instance fails if not created."""
        SCLService._instance = None  # Reset singleton
        
        with pytest.raises(RuntimeError, match="not initialized"):
            SCLService.get_instance()

    def test_lazy_initialization(self) -> None:
        """Test lazy initialization mode.
        
        In lazy mode, models are not loaded until first request.
        This is useful for environments with strict startup timeouts.
        """
        import time
        
        # Create with lazy=True - should be instant
        start = time.perf_counter()
        service = SCLService.create(model="en_core_web_sm", lazy=True)
        creation_time = (time.perf_counter() - start) * 1000
        
        # Service created but not initialized
        assert service._initialized is False
        assert creation_time < 500  # Should be near-instant (no model loading)
        
        # First request triggers initialization
        start = time.perf_counter()
        result = service.process(text="Apple Inc.")
        first_request_time = (time.perf_counter() - start) * 1000
        
        # Should now be initialized
        assert service._initialized is True
        assert result.entities_count > 0
        
        # First request includes init time, so it's slow
        # But service is now warm
        
        # Second request should be fast
        start = time.perf_counter()
        result2 = service.process(text="Google LLC")
        second_request_time = (time.perf_counter() - start) * 1000
        
        # Second request should be much faster than first
        assert second_request_time < first_request_time / 2
