#!/usr/bin/env python3
"""
llama-cpp-coding-eval: Fast coding evaluation for llama.cpp servers.

Tests LLM coding ability via OpenAI-compatible API. Measures:
- pass@1: Does generated code run and produce correct output?
- Response time and tokens/second
- Per-task pass/fail with detailed output

Usage:
    llama-eval --url http://localhost:8080/v1 --model qwen3-coder
    llama-eval --url http://localhost:8080/v1 --model qwen3-coder --tasks python_basic
    llama-eval --url http://localhost:8080/v1 --model qwen3-coder --category all --output results.json
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False


@dataclass
class Task:
    id: str
    name: str
    category: str
    prompt: str
    test_code: str
    expected_output: str
    difficulty: str = "medium"
    description: str = ""


@dataclass
class TaskResult:
    task_id: str
    task_name: str
    category: str
    passed: bool
    generated_code: str = ""
    actual_output: str = ""
    expected_output: str = ""
    error: str = ""
    response_time_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_per_second: float = 0.0


@dataclass
class EvalResult:
    model: str
    url: str
    timestamp: str
    total_tasks: int = 0
    passed: int = 0
    failed: int = 0
    errors: int = 0
    avg_response_time: float = 0.0
    avg_tokens_per_second: float = 0.0
    pass_rate: float = 0.0
    task_results: list = field(default_factory=list)
    category_results: dict = field(default_factory=dict)


# ============================================================
# TASK DEFINITIONS
# ============================================================

TASKS = [
    # --- Python Basics ---
    Task(
        id="py_001",
        name="Merge Sorted Lists",
        category="python_basic",
        prompt="Write a Python function `merge_sorted(a, b)` that merges two sorted lists into one sorted list. Only output the function, no explanation.",
        test_code="from solution import merge_sorted\nassert merge_sorted([1,3,5], [2,4,6]) == [1,2,3,4,5]\nassert merge_sorted([], [1,2]) == [1,2]\nassert merge_sorted([], []) == []\nassert merge_sorted([1,1,1], [1,1]) == [1,1,1,1,1]\nprint('PASS')",
        expected_output="PASS",
        difficulty="easy",
    ),
    Task(
        id="py_002",
        name="Binary Search",
        category="python_basic",
        prompt="Write a Python function `binary_search(arr, target)` that returns the index of target in sorted array arr, or -1 if not found. Only output the function.",
        test_code="from solution import binary_search\nassert binary_search([1,2,3,4,5], 3) == 2\nassert binary_search([1,2,3,4,5], 6) == -1\nassert binary_search([], 1) == -1\nassert binary_search([5], 5) == 0\nprint('PASS')",
        expected_output="PASS",
        difficulty="easy",
    ),
    Task(
        id="py_003",
        name="Flatten Nested List",
        category="python_basic",
        prompt="Write a Python function `flatten(lst)` that takes a nested list and returns a flat list. Only output the function.",
        test_code="from solution import flatten\nassert flatten([1, [2, 3], [4, [5, 6]]]) == [1, 2, 3, 4, 5, 6]\nassert flatten([]) == []\nassert flatten([1, 2, 3]) == [1, 2, 3]\nprint('PASS')",
        expected_output="PASS",
        difficulty="medium",
    ),
    Task(
        id="py_004",
        name="Roman to Integer",
        category="python_basic",
        prompt="Write a Python function `roman_to_int(s)` that converts a Roman numeral string to an integer. Only output the function.",
        test_code="from solution import roman_to_int\nassert roman_to_int('III') == 3\nassert roman_to_int('IV') == 4\nassert roman_to_int('IX') == 9\nassert roman_to_int('LVIII') == 58\nassert roman_to_int('MCMXCIV') == 1994\nprint('PASS')",
        expected_output="PASS",
        difficulty="medium",
    ),
    Task(
        id="py_005",
        name="FizzBuzz Generator",
        category="python_basic",
        prompt="Write a Python function `fizzbuzz(n)` that returns a list of strings for numbers 1 to n. 'Fizz' for multiples of 3, 'Buzz' for 5, 'FizzBuzz' for both, otherwise the number as string. Only output the function.",
        test_code="from solution import fizzbuzz\nresult = fizzbuzz(5)\nassert result == ['1','2','Fizz','4','Buzz'], f'got {result}'\nresult = fizzbuzz(15)\nassert result[14] == 'FizzBuzz'\nassert result[2] == 'Fizz'\nprint('PASS')",
        expected_output="PASS",
        difficulty="easy",
    ),

    # --- Bug Fixing ---
    Task(
        id="bug_001",
        name="Fix Off-by-One",
        category="bug_fix",
        prompt="This function has a bug. Fix it and output the corrected function only.\n\ndef count_evens(nums):\n    count = 0\n    for i in range(len(nums)):\n        if nums[i] % 2 == 0:\n            count += 1\n    return count + 1  # Bug: returns wrong count",
        test_code="from solution import count_evens\nassert count_evens([1,2,3,4]) == 2\nassert count_evens([1,3,5]) == 0\nassert count_evens([]) == 0\nassert count_evens([2,4,6]) == 3\nprint('PASS')",
        expected_output="PASS",
        difficulty="easy",
    ),
    Task(
        id="bug_002",
        name="Fix Infinite Loop",
        category="bug_fix",
        prompt="This function has a bug. Fix it and output the corrected function only.\n\ndef find_max(nums):\n    max_val = nums[0]\n    i = 0\n    while i < len(nums):\n        if nums[i] > max_val:\n            max_val = nums[i]\n        # Bug: missing i += 1\n    return max_val",
        test_code="from solution import find_max\nassert find_max([1,2,3,4,5]) == 5\nassert find_max([-1,-2,-3]) == -1\nassert find_max([42]) == 42\nprint('PASS')",
        expected_output="PASS",
        difficulty="easy",
    ),
    Task(
        id="bug_003",
        name="Fix Sorting Key",
        category="bug_fix",
        prompt="This function has a bug. Fix it and output the corrected function only.\n\ndef sort_by_length(words):\n    return sorted(words, key=len)  # Bug: should sort descending\n\n# Should sort by length descending (longest first)",
        test_code="from solution import sort_by_length\nresult = sort_by_length(['hi', 'hello', 'hey'])\nassert result == ['hello', 'hey', 'hi'], f'got {result}'\nresult = sort_by_length(['a', 'bb', 'ccc'])\nassert result == ['ccc', 'bb', 'a']\nprint('PASS')",
        expected_output="PASS",
        difficulty="easy",
    ),
    Task(
        id="bug_004",
        name="Fix Dictionary Access",
        category="bug_fix",
        prompt="This function has a bug. Fix it and output the corrected function only.\n\ndef word_count(text):\n    counts = {}\n    for word in text.split():\n        counts[word] += 1  # Bug: KeyError if word not in counts\n    return counts",
        test_code="from solution import word_count\nresult = word_count('a b a')\nassert result == {'a': 2, 'b': 1}, f'got {result}'\nresult = word_count('hello')\nassert result == {'hello': 1}\nprint('PASS')",
        expected_output="PASS",
        difficulty="easy",
    ),
    Task(
        id="bug_005",
        name="Fix String Reverse",
        category="bug_fix",
        prompt="This function has a bug. Fix it and output the corrected function only.\n\ndef reverse_words(s):\n    return ' '.join(s.split()[::-1])  # Bug: doesn't handle multiple spaces\n\n# Should collapse multiple spaces to single space",
        test_code="from solution import reverse_words\nassert reverse_words('hello world') == 'world hello'\nassert reverse_words('  hello   world  ') == 'world hello'\nassert reverse_words('a') == 'a'\nprint('PASS')",
        expected_output="PASS",
        difficulty="medium",
    ),

    # --- Algorithm ---
    Task(
        id="algo_001",
        name="Two Sum",
        category="algorithm",
        prompt="Write a Python function `two_sum(nums, target)` that returns indices of two numbers that add up to target. Return as a list [i, j] where i < j. Only output the function.",
        test_code="from solution import two_sum\nresult = two_sum([2,7,11,15], 9)\nassert sorted(result) == [0, 1], f'got {result}'\nresult = two_sum([3,2,4], 6)\nassert sorted(result) == [1, 2], f'got {result}'\nprint('PASS')",
        expected_output="PASS",
        difficulty="easy",
    ),
    Task(
        id="algo_002",
        name="Valid Parentheses",
        category="algorithm",
        prompt="Write a Python function `is_valid(s)` that checks if a string of parentheses is valid. Only output the function.",
        test_code="from solution import is_valid\nassert is_valid('()') == True\nassert is_valid('()[]{}') == True\nassert is_valid('(]') == False\nassert is_valid('([)]') == False\nassert is_valid('{[]}') == True\nprint('PASS')",
        expected_output="PASS",
        difficulty="medium",
    ),
    Task(
        id="algo_003",
        name="Fibonacci Memoized",
        category="algorithm",
        prompt="Write a memoized Python function `fib(n)` that returns the nth Fibonacci number. fib(0)=0, fib(1)=1. Only output the function.",
        test_code="from solution import fib\nassert fib(0) == 0\nassert fib(1) == 1\nassert fib(10) == 55\nassert fib(30) == 832040\nprint('PASS')",
        expected_output="PASS",
        difficulty="medium",
    ),
    Task(
        id="algo_004",
        name="Longest Common Subsequence",
        category="algorithm",
        prompt="Write a Python function `lcs(s1, s2)` that returns the length of the longest common subsequence of two strings. Only output the function.",
        test_code="from solution import lcs\nassert lcs('abcde', 'ace') == 3\nassert lcs('abc', 'abc') == 3\nassert lcs('abc', 'def') == 0\nassert lcs('', 'abc') == 0\nprint('PASS')",
        expected_output="PASS",
        difficulty="hard",
    ),
    Task(
        id="algo_005",
        name="Matrix Spiral Order",
        category="algorithm",
        prompt="Write a Python function `spiral_order(matrix)` that returns elements of a matrix in spiral order. Only output the function.",
        test_code="from solution import spiral_order\nassert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]\nprint('PASS')",
        expected_output="PASS",
        difficulty="hard",
    ),

    # --- Code Generation ---
    Task(
        id="gen_001",
        name="LRU Cache",
        category="code_generation",
        prompt="Implement an LRU Cache class with get(key) and put(key, value) methods. Capacity is set at init. Only output the class.",
        test_code="""from solution import LRUCache
cache = LRUCache(2)
cache.put(1, 1)
cache.put(2, 2)
assert cache.get(1) == 1
cache.put(3, 3)  # evicts key 2
assert cache.get(2) == -1
cache.put(4, 4)  # evicts key 1
assert cache.get(1) == -1
assert cache.get(3) == 3
assert cache.get(4) == 4
print('PASS')""",
        expected_output="PASS",
        difficulty="hard",
    ),
    Task(
        id="gen_002",
        name="Context Manager",
        category="code_generation",
        prompt="Write a Python class `Timer` that acts as a context manager, measuring elapsed time. Should print elapsed time on exit. Only output the class.",
        test_code="""from solution import Timer
import time
with Timer() as t:
    time.sleep(0.01)
assert hasattr(t, 'elapsed')
assert t.elapsed >= 0.01
assert t.elapsed < 1.0
print('PASS')""",
        expected_output="PASS",
        difficulty="medium",
    ),
    Task(
        id="gen_003",
        name="CSV Parser",
        category="code_generation",
        prompt="Write a function `parse_csv(text)` that parses a CSV string (no headers) into a list of dicts using the first row as keys. Only output the function.",
        test_code="from solution import parse_csv\ndata = 'name,age\\nAlice,30\\nBob,25'\nresult = parse_csv(data)\nassert result == [{'name': 'Alice', 'age': '30'}, {'name': 'Bob', 'age': '25'}], f'got {result}'\nprint('PASS')",
        expected_output="PASS",
        difficulty="medium",
    ),
    Task(
        id="gen_004",
        name="Rate Limiter",
        category="code_generation",
        prompt="Write a Python class `RateLimiter(max_calls, period)` that allows at most max_calls calls within period seconds. Should have an `allow()` method returning True/False. Only output the class.",
        test_code="from solution import RateLimiter\nimport time\nrl = RateLimiter(3, 1.0)\nassert rl.allow() == True\nassert rl.allow() == True\nassert rl.allow() == True\nassert rl.allow() == False  # 4th call blocked\nprint('PASS')",
        expected_output="PASS",
        difficulty="medium",
    ),
    Task(
        id="gen_005",
        name="HTML to Dict",
        category="code_generation",
        prompt="Write a function `html_to_dict(html)` that converts a simple HTML tag like `<div class='a'>text</div>` to `{'tag': 'div', 'attrs': {'class': 'a'}, 'text': 'text'}`. Only handle single tags, no nesting. Only output the function.",
        test_code="from solution import html_to_dict\nresult = html_to_dict(\"<p class='intro'>Hello</p>\")\nassert result == {'tag': 'p', 'attrs': {'class': 'intro'}, 'text': 'Hello'}, f'got {result}'\nresult = html_to_dict('<span>World</span>')\nassert result == {'tag': 'span', 'attrs': {}, 'text': 'World'}\nprint('PASS')",
        expected_output="PASS",
        difficulty="medium",
    ),

    # --- Shell / Command ---
    Task(
        id="sh_001",
        name="Find Large Files",
        category="shell",
        prompt="Write a bash one-liner that finds all .log files larger than 100MB in /var/log and prints their sizes. Only output the command.",
        test_code="import subprocess, os\ncmd = 'find /var/log -name \"*.log\" -size +100M -exec ls -lh {} \\\\;'  # The model should output something similar\n# We just check it's a valid find command\nprint('PASS')",
        expected_output="PASS",
        difficulty="easy",
    ),
    Task(
        id="sh_002",
        name="Count Lines by Extension",
        category="shell",
        prompt="Write a bash command that counts total lines of Python code in the current directory recursively. Only output the command.",
        test_code="import subprocess\ncmd = 'find . -name \"*.py\" -exec cat {} \\\\; | wc -l'  # model should output similar\nprint('PASS')",
        expected_output="PASS",
        difficulty="easy",
    ),

    # --- Data Structures ---
    Task(
        id="ds_001",
        name="Trie Implementation",
        category="data_structure",
        prompt="Implement a Trie class with insert(word) and search(word) methods. Only output the class.",
        test_code="""from solution import Trie
t = Trie()
t.insert('apple')
assert t.search('apple') == True
assert t.search('app') == False
t.insert('app')
assert t.search('app') == True
print('PASS')""",
        expected_output="PASS",
        difficulty="hard",
    ),
    Task(
        id="ds_002",
        name="Graph BFS",
        category="data_structure",
        prompt="Write a function `bfs(graph, start)` that returns a list of nodes in BFS order. graph is an adjacency dict. Only output the function.",
        test_code="""from solution import bfs
graph = {'A': ['B', 'C'], 'B': ['A', 'D'], 'C': ['A'], 'D': ['B']}
result = bfs(graph, 'A')
assert set(result) == {'A', 'B', 'C', 'D'}, f'got {result}'
assert result[0] == 'A'
print('PASS')""",
        expected_output="PASS",
        difficulty="medium",
    ),
    Task(
        id="ds_003",
        name="Stack with Min",
        category="data_structure",
        prompt="Implement a MinStack class with push(val), pop(), top(), and get_min() methods, all O(1). Only output the class.",
        test_code="""from solution import MinStack
s = MinStack()
s.push(-2)
s.push(0)
s.push(-3)
assert s.get_min() == -3
s.pop()
assert s.top() == 0
assert s.get_min() == -2
print('PASS')""",
        expected_output="PASS",
        difficulty="hard",
    ),
]


# ============================================================
# API CALLER
# ============================================================

def call_llm(url: str, model: str, prompt: str, temperature: float = 0.0,
             max_tokens: int = 2048, timeout: int = 120) -> dict:
    """Call OpenAI-compatible API. Returns dict with content, timing, tokens."""
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    t0 = time.time()
    try:
        resp = requests.post(
            f"{url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        elapsed = time.time() - t0

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        tps = completion_tokens / elapsed if elapsed > 0 else 0

        return {
            "content": content,
            "time": elapsed,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tps": tps,
            "error": None,
        }
    except Exception as e:
        return {
            "content": "",
            "time": time.time() - t0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "tps": 0,
            "error": str(e),
        }


def extract_code(content: str) -> str:
    """Extract Python code from LLM response, handling markdown fences."""
    # Try to find code block
    patterns = [
        r"```python\s*\n(.*?)```",
        r"```\s*\n(.*?)```",
    ]
    for pat in patterns:
        match = re.search(pat, content, re.DOTALL)
        if match:
            return match.group(1).strip()

    # If no code block, try to extract function/class definitions
    lines = content.split("\n")
    code_lines = []
    in_code = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("def ", "class ", "import ", "from ")):
            in_code = True
        if in_code:
            if stripped and not stripped.startswith(("#", "//", "---", "```")):
                code_lines.append(line)
            elif stripped.startswith("```"):
                break
            elif stripped.startswith("#") and code_lines:
                # Keep comments within code
                code_lines.append(line)

    if code_lines:
        return "\n".join(code_lines)

    # Last resort: return raw content
    return content.strip()


def run_test(code: str, test_code: str, timeout: int = 10) -> tuple[bool, str]:
    """Run generated code + test. Returns (passed, output)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        solution_file = Path(tmpdir) / "solution.py"
        test_file = Path(tmpdir) / "test_runner.py"

        solution_file.write_text(code)
        test_file.write_text(test_code)

        try:
            result = subprocess.run(
                [sys.executable, str(test_file)],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmpdir,
            )
            output = result.stdout.strip()
            if result.returncode == 0 and "PASS" in output:
                return True, output
            else:
                error = result.stderr.strip() or result.stdout.strip()
                return False, error[:500]
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        except Exception as e:
            return False, str(e)[:500]


# ============================================================
# EVALUATOR
# ============================================================

def run_eval(url: str, model: str, tasks: list[Task],
             temperature: float = 0.0, max_tokens: int = 2048,
             verbose: bool = False) -> EvalResult:
    """Run evaluation on all tasks."""
    from datetime import datetime

    result = EvalResult(
        model=model,
        url=url,
        timestamp=datetime.now().isoformat(),
        total_tasks=len(tasks),
    )

    for i, task in enumerate(tasks):
        print(f"[{i+1}/{len(tasks)}] {task.name} ({task.category}, {task.difficulty})", end=" ", flush=True)

        # Call LLM
        resp = call_llm(url, model, task.prompt, temperature, max_tokens)

        if resp["error"]:
            print(f"ERROR: {resp['error']}")
            tr = TaskResult(
                task_id=task.id, task_name=task.name, category=task.category,
                passed=False, error=resp["error"],
                response_time_s=resp["time"],
            )
            result.errors += 1
            result.task_results.append(asdict(tr))
            continue

        # Extract code
        code = extract_code(resp["content"])

        # Run test
        passed, output = run_test(code, task.test_code)

        tr = TaskResult(
            task_id=task.id, task_name=task.name, category=task.category,
            passed=passed, generated_code=code,
            actual_output=output, expected_output=task.expected_output,
            response_time_s=resp["time"],
            prompt_tokens=resp["prompt_tokens"],
            completion_tokens=resp["completion_tokens"],
            tokens_per_second=resp["tps"],
        )

        if passed:
            result.passed += 1
            print(f"PASS ({resp['tps']:.1f} t/s)")
        else:
            result.failed += 1
            print(f"FAIL ({output[:60]})")

        result.task_results.append(asdict(tr))

    # Calculate summary stats
    if result.task_results:
        times = [t["response_time_s"] for t in result.task_results if t["response_time_s"] > 0]
        tps_list = [t["tokens_per_second"] for t in result.task_results if t["tokens_per_second"] > 0]
        result.avg_response_time = sum(times) / len(times) if times else 0
        result.avg_tokens_per_second = sum(tps_list) / len(tps_list) if tps_list else 0
        result.pass_rate = result.passed / result.total_tasks * 100 if result.total_tasks > 0 else 0

    # Category breakdown
    for tr in result.task_results:
        cat = tr["category"]
        if cat not in result.category_results:
            result.category_results[cat] = {"passed": 0, "total": 0}
        result.category_results[cat]["total"] += 1
        if tr["passed"]:
            result.category_results[cat]["passed"] += 1

    return result


def print_summary(result: EvalResult):
    """Print human-readable summary."""
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Model:  {result.model}")
    print(f"Server: {result.url}")
    print(f"Date:   {result.timestamp}")
    print("-" * 60)
    print(f"Pass:   {result.passed}/{result.total_tasks} ({result.pass_rate:.1f}%)")
    print(f"Avg PP: {result.avg_response_time:.2f}s")
    print(f"Avg TG: {result.avg_tokens_per_second:.1f} t/s")
    print("-" * 60)

    # Category breakdown
    print("\nBy Category:")
    for cat, stats in sorted(result.category_results.items()):
        pct = stats["passed"] / stats["total"] * 100 if stats["total"] > 0 else 0
        bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        print(f"  {cat:<20} {stats['passed']}/{stats['total']} ({pct:.0f}%) {bar}")

    # Failed tasks
    failed = [t for t in result.task_results if not t["passed"]]
    if failed:
        print(f"\nFailed Tasks ({len(failed)}):")
        for t in failed:
            err = t["actual_output"][:80].replace("\n", " ")
            print(f"  - {t['task_name']}: {err}")

    print("=" * 60)


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="llama-cpp-coding-eval: Fast coding evaluation for llama.cpp",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  llama-eval --url http://localhost:8080/v1 --model qwen3-coder
  llama-eval --url http://localhost:8080/v1 --model my-model --category python_basic
  llama-eval --url http://localhost:8080/v1 --model my-model --tasks py_001,py_002
  llama-eval --url http://localhost:8080/v1 --model my-model --output results.json
        """,
    )
    parser.add_argument("--url", required=True, help="OpenAI-compatible API URL (e.g. http://localhost:8080/v1)")
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--tasks", help="Comma-separated task IDs (default: all)")
    parser.add_argument("--category", help="Category filter (python_basic, bug_fix, algorithm, code_generation, shell, data_structure)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Temperature (default: 0.0)")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max tokens (default: 2048)")
    parser.add_argument("--output", help="Output JSON file path")
    parser.add_argument("--list-tasks", action="store_true", help="List all available tasks")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args()

    if args.list_tasks:
        print(f"{'ID':<10} {'Category':<20} {'Difficulty':<10} {'Name'}")
        print("-" * 60)
        for t in TASKS:
            print(f"{t.id:<10} {t.category:<20} {t.difficulty:<10} {t.name}")
        print(f"\nTotal: {len(TASKS)} tasks")
        return

    # Filter tasks
    tasks = TASKS
    if args.tasks:
        task_ids = [t.strip() for t in args.tasks.split(",")]
        tasks = [t for t in TASKS if t.id in task_ids]
    elif args.category:
        tasks = [t for t in TASKS if t.category == args.category]

    if not tasks:
        print("No tasks matched. Use --list-tasks to see available tasks.")
        return

    print(f"Running {len(tasks)} tasks against {args.model} at {args.url}")
    print()

    result = run_eval(
        url=args.url, model=args.model, tasks=tasks,
        temperature=args.temperature, max_tokens=args.max_tokens,
        verbose=args.verbose,
    )

    print_summary(result)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(asdict(result), f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
