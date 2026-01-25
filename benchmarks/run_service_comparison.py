"""Benchmark: Script Mode vs Service Mode.

Demonstrates the performance difference between:
1. Script mode: Each run loads models from scratch
2. Service mode: Models are pre-loaded, requests use warm cache
"""

import time
from statistics import mean, stdev

import structlog

# Suppress logs for cleaner output
structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(40),  # ERROR only
)


def benchmark_script_mode(text: str, runs: int = 5) -> dict:
    """Benchmark script mode (cold start each time)."""
    from src.extractors.text_extractor import TextExtractor, clear_model_cache
    from src.core.merger import SemanticMerger
    from src.confidence.scorer import ConfidenceScorer
    
    latencies = []
    
    for _ in range(runs):
        # Clear cache to simulate fresh script run
        clear_model_cache()
        
        start = time.perf_counter()
        
        extractor = TextExtractor(model_name="en_core_web_lg")
        merger = SemanticMerger()
        scorer = ConfidenceScorer()
        
        entities, relations = extractor.extract(text)
        core = merger.merge([(entities, relations)])
        confidence = scorer.compute(core)
        
        latency = (time.perf_counter() - start) * 1000
        latencies.append(latency)
    
    return {
        "mode": "Script (Cold Start)",
        "runs": runs,
        "latencies": latencies,
        "mean_ms": mean(latencies),
        "stdev_ms": stdev(latencies) if len(latencies) > 1 else 0,
        "min_ms": min(latencies),
        "max_ms": max(latencies),
    }


def benchmark_service_mode(text: str, runs: int = 5) -> dict:
    """Benchmark service mode (warm cache)."""
    from src.service import SCLService
    
    # Initialize service once (startup cost)
    init_start = time.perf_counter()
    service = SCLService.create(model="en_core_web_lg", warmup=True)
    init_time = (time.perf_counter() - init_start) * 1000
    
    # Run requests on warm cache
    latencies = []
    for _ in range(runs):
        result = service.process(text=text)
        latencies.append(result.latency_ms)
    
    return {
        "mode": "Service (Warm Cache)",
        "runs": runs,
        "init_time_ms": init_time,
        "latencies": latencies,
        "mean_ms": mean(latencies),
        "stdev_ms": stdev(latencies) if len(latencies) > 1 else 0,
        "min_ms": min(latencies),
        "max_ms": max(latencies),
    }


def main():
    """Run comparison benchmark."""
    test_text = """
    Apple Inc. announced a groundbreaking partnership with Microsoft Corporation
    during the Consumer Electronics Show in Las Vegas. CEO Tim Cook revealed that
    the collaboration would focus on artificial intelligence and cloud computing.
    """
    
    runs = 5
    
    print("=" * 70)
    print("SCRIPT MODE vs SERVICE MODE BENCHMARK")
    print("=" * 70)
    print(f"\nTest: {runs} requests per mode")
    print(f"Model: en_core_web_lg")
    print()
    
    # Benchmark service mode first (to establish warm cache baseline)
    print("[1] Benchmarking SERVICE MODE (warm cache)...")
    service_results = benchmark_service_mode(test_text, runs)
    print(f"    Init time: {service_results['init_time_ms']:.0f}ms (one-time cost)")
    print(f"    Request latencies: {[f'{l:.1f}ms' for l in service_results['latencies']]}")
    print(f"    Mean: {service_results['mean_ms']:.1f}ms ± {service_results['stdev_ms']:.1f}ms")
    
    # Benchmark script mode
    print(f"\n[2] Benchmarking SCRIPT MODE (cold start each time)...")
    script_results = benchmark_script_mode(test_text, runs)
    print(f"    Request latencies: {[f'{l:.0f}ms' for l in script_results['latencies']]}")
    print(f"    Mean: {script_results['mean_ms']:.0f}ms ± {script_results['stdev_ms']:.0f}ms")
    
    # Comparison
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)
    
    speedup = script_results['mean_ms'] / service_results['mean_ms']
    time_saved = script_results['mean_ms'] - service_results['mean_ms']
    
    print(f"""
┌────────────────────────────────────────────────────────────────────┐
│ Metric                    │ Script Mode    │ Service Mode  │ Δ     │
├────────────────────────────────────────────────────────────────────┤
│ Mean Latency              │ {script_results['mean_ms']:>10.0f}ms │ {service_results['mean_ms']:>10.1f}ms │ {speedup:>4.0f}x │
│ Min Latency               │ {script_results['min_ms']:>10.0f}ms │ {service_results['min_ms']:>10.1f}ms │       │
│ Max Latency               │ {script_results['max_ms']:>10.0f}ms │ {service_results['max_ms']:>10.1f}ms │       │
│ Std Dev                   │ {script_results['stdev_ms']:>10.0f}ms │ {service_results['stdev_ms']:>10.1f}ms │       │
│ Init Overhead             │ {0:>10.0f}ms │ {service_results['init_time_ms']:>10.0f}ms │ once  │
└────────────────────────────────────────────────────────────────────┘
""")
    
    print(f"🏆 SERVICE MODE is {speedup:.0f}x FASTER per request")
    print(f"⏱️  Saves {time_saved:.0f}ms per request after init")
    print(f"📈 Breakeven: {service_results['init_time_ms'] / time_saved:.1f} requests")
    print()
    print("RECOMMENDATION: Deploy SCL as a persistent service for production.")
    print("=" * 70)


if __name__ == "__main__":
    main()
