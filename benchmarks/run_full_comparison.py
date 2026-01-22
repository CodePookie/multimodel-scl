"""Full Model Comparison Benchmark.

Compares SCL against baseline approaches:
1. Embedding-Only (SentenceTransformers + ResNet)
2. CLIP-style (embedding alignment) - if available
3. SCL with different spaCy models

Metrics:
- Latency (ms)
- Memory usage (MB)
- Storage footprint (KB)
- Token/dimension count
- Interpretability score
"""

import argparse
import json
import time
import tracemalloc
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import structlog

# Use simple console logger
logger = structlog.get_logger(__name__)


@dataclass
class BenchmarkResult:
    """Result from a single benchmark run."""
    
    model_name: str
    approach: str
    latency_ms: float
    memory_mb: float
    storage_kb: float
    dimensions_or_entities: int
    interpretable: bool
    confidence: float | None
    notes: str


def benchmark_scl(
    text: str,
    model_name: str = "en_core_web_lg",
) -> BenchmarkResult:
    """Benchmark SCL pipeline."""
    from src.extractors.text_extractor import TextExtractor, preload_model, clear_model_cache
    from src.core.merger import SemanticMerger
    from src.confidence.scorer import ConfidenceScorer
    from src.confidence.gate import ConfidenceGate
    from src.core.schema import SemanticCore
    
    # Clear cache to measure cold start
    clear_model_cache()
    
    # Measure model loading
    load_start = time.perf_counter()
    preload_model(model_name)
    load_time = (time.perf_counter() - load_start) * 1000
    
    # Create extractor with specific model
    extractor = TextExtractor(model_name=model_name)
    merger = SemanticMerger()
    scorer = ConfidenceScorer()
    gate = ConfidenceGate(threshold=0.7)
    
    # Process with memory tracking
    tracemalloc.start()
    start_time = time.perf_counter()
    
    # Extract
    entities, relations = extractor.extract(text)
    
    # Merge (single modality)
    core = merger.merge([(entities, relations)])
    
    # Score
    confidence = scorer.compute(core)
    
    # Gate check
    decision = gate.evaluate(core, ["text"])
    
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    # Token count
    try:
        import tiktoken
        tokenizer = tiktoken.get_encoding("cl100k_base")
        json_output = core.model_dump_json()
        token_count = len(tokenizer.encode(json_output))
    except Exception:
        token_count = 0
        json_output = core.model_dump_json()
    
    storage_bytes = len(json_output.encode("utf-8"))
    
    return BenchmarkResult(
        model_name=model_name,
        approach="SCL (Semantic Compression)",
        latency_ms=round(elapsed_ms, 2),
        memory_mb=round(peak / 1024 / 1024, 2),
        storage_kb=round(storage_bytes / 1024, 2),
        dimensions_or_entities=len(core.entities),
        interpretable=True,
        confidence=round(confidence, 3),
        notes=f"Load time: {load_time:.0f}ms, Tokens: {token_count}",
    )


def benchmark_embedding_only(text: str) -> BenchmarkResult:
    """Benchmark embedding-only baseline."""
    from baselines.embedding_only import EmbeddingOnlyBaseline
    
    baseline = EmbeddingOnlyBaseline()
    
    # Warm up model
    _ = baseline.process(text="warmup")
    
    # Actual benchmark
    tracemalloc.start()
    start_time = time.perf_counter()
    
    result = baseline.process(text=text)
    
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    return BenchmarkResult(
        model_name="all-MiniLM-L6-v2",
        approach="Embedding-Only (Dense)",
        latency_ms=round(result.latency_ms, 2),
        memory_mb=round(result.memory_bytes / 1024 / 1024, 2),
        storage_kb=round(result.storage_bytes / 1024, 2),
        dimensions_or_entities=result.total_dimensions,
        interpretable=False,
        confidence=None,
        notes="Dense 384-dim embeddings, no semantic extraction",
    )


def benchmark_clip(text: str) -> BenchmarkResult | None:
    """Benchmark CLIP baseline (if available)."""
    try:
        import clip
        import torch
    except ImportError:
        logger.warning("clip_not_available", message="CLIP not installed, skipping")
        return None
    
    from baselines.clip_baseline import CLIPBaseline
    
    baseline = CLIPBaseline()
    
    tracemalloc.start()
    start_time = time.perf_counter()
    
    result = baseline.process(text=text)
    
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    return BenchmarkResult(
        model_name="ViT-B/32",
        approach="CLIP (Embedding Alignment)",
        latency_ms=round(result.latency_ms, 2),
        memory_mb=round(result.memory_bytes / 1024 / 1024, 2),
        storage_kb=round(result.storage_bytes / 1024, 2),
        dimensions_or_entities=512,  # CLIP embedding dim
        interpretable=False,
        confidence=None,
        notes="512-dim aligned embeddings, text only",
    )


def run_comparison(
    text: str,
    models: list[str],
    runs: int = 3,
) -> list[BenchmarkResult]:
    """Run full comparison benchmark."""
    results: list[BenchmarkResult] = []
    
    print("\n" + "=" * 80)
    print("FULL MODEL COMPARISON BENCHMARK")
    print("=" * 80)
    print(f"\nTest text ({len(text)} chars): {text[:100]}...")
    print(f"Runs per model: {runs}")
    print()
    
    # Benchmark SCL with different models
    for model in models:
        print(f"\n[SCL] Benchmarking {model}...")
        latencies = []
        
        for i in range(runs):
            result = benchmark_scl(text, model_name=model)
            latencies.append(result.latency_ms)
            if i == runs - 1:  # Use last run
                result.latency_ms = round(sum(latencies) / len(latencies), 2)
                results.append(result)
        
        print(f"  → Avg latency: {result.latency_ms:.2f}ms, Entities: {result.dimensions_or_entities}")
    
    # Benchmark embedding-only
    print("\n[Baseline] Benchmarking Embedding-Only...")
    try:
        latencies = []
        for i in range(runs):
            result = benchmark_embedding_only(text)
            latencies.append(result.latency_ms)
            if i == runs - 1:
                result.latency_ms = round(sum(latencies) / len(latencies), 2)
                results.append(result)
        print(f"  → Avg latency: {result.latency_ms:.2f}ms, Dims: {result.dimensions_or_entities}")
    except Exception as e:
        print(f"  → FAILED: {e}")
    
    # Benchmark CLIP (optional)
    print("\n[Baseline] Benchmarking CLIP...")
    clip_result = benchmark_clip(text)
    if clip_result:
        results.append(clip_result)
        print(f"  → Latency: {clip_result.latency_ms:.2f}ms")
    else:
        print("  → SKIPPED (CLIP not installed)")
    
    return results


def print_comparison_table(results: list[BenchmarkResult]) -> None:
    """Print formatted comparison table."""
    print("\n" + "=" * 100)
    print("BENCHMARK RESULTS")
    print("=" * 100)
    
    # Header
    print(f"\n{'Approach':<35} {'Model':<20} {'Latency':<12} {'Memory':<10} {'Storage':<10} {'Size':<10} {'Interp':<8}")
    print("-" * 100)
    
    # Sort by latency
    sorted_results = sorted(results, key=lambda r: r.latency_ms)
    baseline_latency = max(r.latency_ms for r in sorted_results)
    
    for r in sorted_results:
        speedup = baseline_latency / r.latency_ms if r.latency_ms > 0 else 0
        size_label = f"{r.dimensions_or_entities} ent" if r.interpretable else f"{r.dimensions_or_entities} dim"
        interp = "✓" if r.interpretable else "✗"
        
        print(
            f"{r.approach:<35} "
            f"{r.model_name:<20} "
            f"{r.latency_ms:>8.2f}ms "
            f"{r.memory_mb:>7.2f}MB "
            f"{r.storage_kb:>7.2f}KB "
            f"{size_label:<10} "
            f"{interp:<8}"
        )
    
    print("-" * 100)
    
    # Winner analysis
    print("\n📊 ANALYSIS")
    print("-" * 50)
    
    fastest = min(results, key=lambda r: r.latency_ms)
    smallest_storage = min(results, key=lambda r: r.storage_kb)
    interpretable = [r for r in results if r.interpretable]
    
    print(f"🏆 Fastest:          {fastest.approach} ({fastest.latency_ms:.2f}ms)")
    print(f"💾 Smallest Storage: {smallest_storage.approach} ({smallest_storage.storage_kb:.2f}KB)")
    
    if interpretable:
        best_conf = max(interpretable, key=lambda r: r.confidence or 0)
        print(f"🎯 Best Confidence:  {best_conf.approach} ({best_conf.confidence:.3f})")
    
    # SCL vs Embedding comparison
    scl_results = [r for r in results if "SCL" in r.approach]
    emb_results = [r for r in results if "Embedding" in r.approach]
    
    if scl_results and emb_results:
        scl_best = min(scl_results, key=lambda r: r.latency_ms)
        emb = emb_results[0]
        
        print("\n📈 SCL vs Embedding-Only Comparison:")
        print(f"  • Latency: {scl_best.latency_ms:.2f}ms vs {emb.latency_ms:.2f}ms ({emb.latency_ms/scl_best.latency_ms:.1f}x {'faster' if scl_best.latency_ms < emb.latency_ms else 'slower'})")
        print(f"  • Storage: {scl_best.storage_kb:.2f}KB vs {emb.storage_kb:.2f}KB ({emb.storage_kb/scl_best.storage_kb:.1f}x {'smaller' if scl_best.storage_kb < emb.storage_kb else 'larger'})")
        print(f"  • Interpretable: SCL=✓, Embedding=✗")


def save_results(
    results: list[BenchmarkResult],
    output_path: Path,
) -> None:
    """Save results to JSON file."""
    output = {
        "timestamp": datetime.now().isoformat(),
        "results": [asdict(r) for r in results],
    }
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_path}")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Full Model Comparison Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m benchmarks.run_full_comparison
  python -m benchmarks.run_full_comparison --models lg trf
  python -m benchmarks.run_full_comparison --runs 5 --output results.json
        """,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["en_core_web_lg"],
        help="spaCy models to benchmark (default: en_core_web_lg)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of runs per model (default: 3)",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Custom test text (default: sample paragraph)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="logs/full_comparison.json",
        help="Output JSON path",
    )
    args = parser.parse_args()
    
    # Expand model shortcuts
    model_map = {
        "sm": "en_core_web_sm",
        "md": "en_core_web_md",
        "lg": "en_core_web_lg",
        "trf": "en_core_web_trf",
    }
    models = [model_map.get(m, m) for m in args.models]
    
    # Default test text
    test_text = args.text or """
    Apple Inc. announced a groundbreaking partnership with Microsoft Corporation
    during the Consumer Electronics Show in Las Vegas on January 15, 2026. CEO
    Tim Cook revealed that the collaboration would focus on artificial intelligence
    and cloud computing. The stock price jumped 5% to $195.50 per share. A sleek
    new MacBook Pro was displayed alongside Surface devices. Analysts from Goldman
    Sachs predicted this would generate $10 billion in combined revenue by 2028.
    John Smith, VP of Engineering, demonstrated the integration between Siri and
    Cortana. The presentation featured a dog mascot named Byte playing with a
    robotic ball on stage, delighting the audience of over 5,000 attendees.
    """
    
    # Run benchmarks
    results = run_comparison(
        text=test_text.strip(),
        models=models,
        runs=args.runs,
    )
    
    # Print results
    print_comparison_table(results)
    
    # Save results
    save_results(results, Path(args.output))


if __name__ == "__main__":
    main()
