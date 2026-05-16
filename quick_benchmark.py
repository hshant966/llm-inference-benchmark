#!/usr/bin/env python3
"""
Quick Claude Model Latency Test - No external dependencies
Tests with single API call, measures time and basic metrics
"""

import os
import time
import json
from typing import Dict

class QuickBenchmark:
    def __init__(self, api_key: str = None):
        from anthropic import Anthropic
        self.client = Anthropic(api_key=api_key or os.getenv('ANTHROPIC_API_KEY'))

        self.results = []

    def test_model(self, model: str, prompt: str, max_tokens: int = 100):
        """Test a single model with a simple prompt"""
        print(f"\nTesting: {model}")
        print(f"Prompt: '{prompt[:50]}...'")
        print(f"Max tokens: {max_tokens}")

        try:
            print("Sending request...")
            start = time.perf_counter()

            response = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=0.5,
                messages=[{"role": "user", "content": prompt}]
            )

            end = time.perf_counter()

            elapsed_ms = (end - start) * 1000
            tokens_per_sec = response.usage.output_tokens / (elapsed_ms / 1000)

            result = {
                "model": model,
                "total_latency_ms": round(elapsed_ms, 2),
                "output_tokens": response.usage.output_tokens,
                "input_tokens": response.usage.input_tokens,
                "tokens_per_second": round(tokens_per_sec, 2),
                "response": response.content[0].text[:100]
            }

            self.results.append(result)

            print(f"✅ Success!")
            print(f"   Total time: {elapsed_ms:.0f}ms")
            print(f"   Output tokens: {response.usage.output_tokens}")
            print(f"   Tokens/sec: {tokens_per_sec:.1f}")
            print(f"   Sample: '{result['response'][:50]}...'")

        except Exception as e:
            result = {"model": model, "error": str(e)}
            self.results.append(result)
            print(f"❌ Error: {e}")

    def print_summary(self):
        """Print comparison table"""
        print("\n" + "=" * 100)
        print("MODEL COMPARISON RESULTS")
        print("=" * 100)

        # Table header
        print("\n{:<25} {:>15} {:>15} {:>15} {:>15}".format(
            "Model", "Latency (ms)", "Output Tokens", "Tokens/sec", "Input Tokens"
        ))
        print("-" * 100)

        for r in self.results:
            if 'error' not in r:
                print("{:<25} {:>15} {:>15} {:>15} {:>15}".format(
                    r['model'],
                    r['total_latency_ms'],
                    r['output_tokens'],
                    r['tokens_per_second'],
                    r['input_tokens']
                ))
            else:
                print("{:<25} {:>80}".format(r['model'], f"Error: {r['error']}"))

        print("=" * 100)

        # Save results
        if self.results:
            with open('benchmark_results.json', 'w') as f:
                json.dump(self.results, f, indent=2)
            print("\n✓ Raw results saved to benchmark_results.json")

def main():
    print("=" * 80)
    print("CLAUDE MODEL QUICK BENCHMARK")
    print("=" * 80)

    # Get API key
    api_key = os.getenv('ANTHROPIC_API_KEY')
    if not api_key:
        api_key = input("\nEnter Anthropic API key: ").strip()

    benchmark = QuickBenchmark(api_key)

    # Test prompt
    test_prompt = """
    Explain how modern AI systems process and understand human language.
    Keep it concise, around 500 words, with clear technical details.
    """

    models = [
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "claude-haiku-4-5-20251001"
    ]

    print(f"\nWill test {len(models)} models")
    print(f"Each tested with ~{len(models)*1}s total time\n")

    for model in models:
        benchmark.test_model(model, test_prompt, max_tokens=500)

    benchmark.print_summary()

if __name__ == "__main__":
    main()
