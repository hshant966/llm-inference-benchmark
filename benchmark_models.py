#!/usr/bin/env python3
"""
Claude Model Latency & Performance Benchmark
Tests all available models with various parameters
"""

import os
import time
import json
import statistics
from typing import Dict, List, Tuple
from dataclasses import dataclass, asdict
from anthropic import Anthropic
import pandas as pd
import matplotlib.pyplot as plt

@dataclass
class BenchmarkResult:
    model: str
    max_tokens: int
    temperature: float
    top_p: float
    latency_ttft_ms: float  # Time to first token
    latency_total_ms: float  # Total completion time
    tokens_per_second: float
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    error: str = None

class ClaudeBenchmark:
    def __init__(self, api_key: str = None):
        self.client = Anthropic(api_key=api_key or os.getenv('ANTHROPIC_API_KEY'))
        self.results: List[BenchmarkResult] = []

        # Model configurations to test
        self.models_to_test = [
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "claude-haiku-4-5-20251001"
        ]

        # Parameter variations to test
        self.max_tokens_options = [100, 500, 1000]
        self.temperature_options = [0.0, 0.5, 1.0]
        self.top_p_options = [0.9, 1.0]

        # Standard test prompt
        self.test_prompt = """
        Write a detailed technical explanation about distributed systems architecture.
        Include topics like consensus algorithms, fault tolerance, and scalability patterns.
        Make it comprehensive and informative.

        The response should be structured with clear sections and detailed explanations.
        """

    def measure_latency(self, model: str, max_tokens: int, temperature: float, top_p: float) -> BenchmarkResult:
        """Measure latency and performance for a specific model configuration"""
        try:
            start_time = time.time()

            response = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                messages=[
                    {"role": "user", "content": self.test_prompt}
                ]
            )

            end_time = time.time()

            # Anthropic API provides token counts in usage
            prompt_tokens = response.usage.input_tokens
            completion_tokens = response.usage.output_tokens
            total_tokens = prompt_tokens + completion_tokens

            total_latency = (end_time - start_time) * 1000  # Convert to ms

            # Note: Anthropic API streams responses, but for non-streaming we measure total time
            # For TTFT, we'd need streaming - simplified here as total/2
            estimated_ttft = total_latency / 2

            tokens_per_second = completion_tokens / (total_latency / 1000) if total_latency > 0 else 0

            return BenchmarkResult(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                latency_ttft_ms=estimated_ttft,
                latency_total_ms=total_latency,
                tokens_per_second=tokens_per_second,
                total_tokens=total_tokens,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens
            )

        except Exception as e:
            return BenchmarkResult(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                latency_ttft_ms=0,
                latency_total_ms=0,
                tokens_per_second=0,
                total_tokens=0,
                prompt_tokens=0,
                completion_tokens=0,
                error=str(e)
            )

    def run_benchmarks(self):
        """Run all benchmark combinations"""
        print("=" * 80)
        print("CLAUDE MODEL BENCHMARK")
        print("=" * 80)
        print(f"\nTesting {len(self.models_to_test)} models")
        print(f"Parameter combinations: {len(self.max_tokens_options) * len(self.temperature_options) * len(self.top_p_options)} per model")
        print(f"Total tests: {len(self.models_to_test) * len(self.max_tokens_options) * len(self.temperature_options) * len(self.top_p_options)}\n")

        total_tests = len(self.models_to_test) * len(self.max_tokens_options) * len(self.temperature_options) * len(self.top_p_options)
        completed = 0

        for model in self.models_to_test:
            print(f"\n{'='*80}")
            print(f"Testing: {model}")
            print('='*80)

            for max_tokens in self.max_tokens_options:
                for temperature in self.temperature_options:
                    for top_p in self.top_p_options:
                        completed += 1
                        print(f"[{completed}/{total_tests}] max_tokens={max_tokens}, temp={temperature}, top_p={top_p}")

                        result = self.measure_latency(model, max_tokens, temperature, top_p)
                        self.results.append(result)

                        if result.error:
                            print(f"  ❌ Error: {result.error}")
                        else:
                            print(f"  ✓ Total latency: {result.latency_total_ms:.0f}ms")
                            print(f"  ✓ Tokens/sec: {result.tokens_per_second:.1f}")

                        # Small delay to avoid rate limits
                        time.sleep(1)

    def generate_reports(self, output_dir: str = "benchmark_results"):
        """Generate CSV and chart reports"""
        os.makedirs(output_dir, exist_ok=True)

        # Convert to DataFrame
        df = pd.DataFrame([asdict(r) for r in self.results])

        # Save raw data
        csv_path = os.path.join(output_dir, "benchmark_raw.csv")
        df.to_csv(csv_path, index=False)
        print(f"\n✓ Raw data saved to: {csv_path}")

        # Generate summary statistics
        summary = df.groupby('model').agg({
            'latency_total_ms': ['mean', 'min', 'max'],
            'tokens_per_second': ['mean', 'min', 'max'],
            'total_tokens': 'mean'
        }).round(2)

        summary_path = os.path.join(output_dir, "summary.csv")
        summary.to_csv(summary_path)
        print(f"✓ Summary saved to: {summary_path}")

        # Create charts
        self._create_charts(df, output_dir)

        # Print formatted summary to console
        self._print_summary(summary)

        return df, summary

    def _create_charts(self, df: pd.DataFrame, output_dir: str):
        """Create visualization charts"""
        plt.style.use('seaborn-darkgrid')
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Claude Model Performance Comparison', fontsize=16, fontweight='bold')

        # Chart 1: Average latency by model (different max_tokens)
        pivot_latency = df.pivot_table(
            values='latency_total_ms',
            index='model',
            columns='max_tokens',
            aggfunc='mean'
        )
        pivot_latency.plot(kind='bar', ax=axes[0, 0])
        axes[0, 0].set_title('Average Total Latency by Model & Max Tokens')
        axes[0, 0].set_ylabel('Latency (ms)')
        axes[0, 0].set_xlabel('Model')
        axes[0, 0].legend(title='Max Tokens')

        # Chart 2: Tokens per second by model
        pivot_tps = df.pivot_table(
            values='tokens_per_second',
            index='model',
            columns='max_tokens',
            aggfunc='mean'
        )
        pivot_tps.plot(kind='bar', ax=axes[0, 1])
        axes[0, 1].set_title('Tokens/Second by Model & Max Tokens')
        axes[0, 1].set_ylabel('Tokens/sec')
        axes[0, 1].set_xlabel('Model')
        axes[0, 1].legend(title='Max Tokens')

        # Chart 3: Latency distribution (box plot)
        df.boxplot(column='latency_total_ms', by='model', ax=axes[1, 0])
        axes[1, 0].set_title('Latency Distribution by Model')
        axes[1, 0].set_ylabel('Latency (ms)')
        axes[1, 0].set_xlabel('Model')

        # Chart 4: Temperature effect on latency (for fixed max_tokens=500)
        temp_df = df[df['max_tokens'] == 500]
        temp_pivot = temp_df.pivot_table(
            values='tokens_per_second',
            index='model',
            columns='temperature',
            aggfunc='mean'
        )
        temp_pivot.plot(kind='bar', ax=axes[1, 1])
        axes[1, 1].set_title('Temperature Effect on Throughput (max_tokens=500)')
        axes[1, 1].set_ylabel('Tokens/sec')
        axes[1, 1].set_xlabel('Model')
        axes[1, 1].legend(title='Temperature')

        plt.tight_layout()
        chart_path = os.path.join(output_dir, "performance_charts.png")
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        print(f"✓ Charts saved to: {chart_path}")
        plt.close()

    def _print_summary(self, summary):
        """Print formatted summary table"""
        print("\n" + "=" * 80)
        print("PERFORMANCE SUMMARY")
        print("=" * 80)
        print("\n{:<25} {:<15} {:<15} {:<15}".format(
            "Model", "Avg Latency(ms)", "Avg TPS", "Avg Tokens"
        ))
        print("-" * 80)

        for model in summary.index:
            avg_latency = summary.loc[model, ('latency_total_ms', 'mean')]
            avg_tps = summary.loc[model, ('tokens_per_second', 'mean')]
            avg_tokens = summary.loc[model, ('total_tokens', 'mean')]

            print("{:<25} {:<15.0f} {:<15.1f} {:<15.0f}".format(
                model, avg_latency, avg_tps, avg_tokens
            ))

        print("=" * 80)

def main():
    """Main entry point"""
    print("\n" + "=" * 80)
    print("CLAUDE MODEL LATENCY & PERFORMANCE TEST")
    print("=" * 80)

    # Check API key
    api_key = os.getenv('ANTHROPIC_API_KEY')
    if not api_key:
        print("\n⚠️  ANTHROPIC_API_KEY not found in environment.")
        api_key = input("Please enter your Anthropic API key: ").strip()

    benchmark = ClaudeBenchmark(api_key)

    try:
        # Run benchmarks
        benchmark.run_benchmarks()

        # Generate reports
        print("\n" + "=" * 80)
        print("Generating reports...")
        print("=" * 80)
        df, summary = benchmark.generate_reports()

        print("\n✅ Benchmark complete!")
        print(f"\n📊 Results saved in 'benchmark_results/' directory:")
        print("   - benchmark_raw.csv: All raw test data")
        print("   - summary.csv: Statistical summary")
        print("   - performance_charts.png: Visual comparisons")

        print("\n💡 Tip: Open the CSV files in Excel/Google Sheets for detailed analysis")

    except KeyboardInterrupt:
        print("\n\n⚠️  Benchmark interrupted by user")
        if benchmark.results:
            benchmark.generate_reports()
            print("✓ Partial results saved")
    except Exception as e:
        print(f"\n❌ Benchmark failed: {e}")
        raise

if __name__ == "__main__":
    main()
