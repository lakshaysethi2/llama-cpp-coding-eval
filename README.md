# llama-cpp-coding-eval

Fast coding evaluation harness for llama.cpp and OpenAI-compatible servers.

Measures **pass@1** (does code work?), **speed** (tokens/second), and **category breakdown** across 25 coding tasks.

## Quick Start

```bash
# Install
pip install -e .

# Run evaluation
llama-eval --url http://localhost:8080/v1 --model qwen3-coder

# Run specific category
llama-eval --url http://localhost:8080/v1 --model my-model --category algorithm

# Save results
llama-eval --url http://localhost:8080/v1 --model my-model --output results.json

# List all tasks
llama-eval --list-tasks
```

## Tasks (25 total)

| Category | Tasks | Difficulty |
|----------|-------|------------|
| python_basic | 5 | easy-medium |
| bug_fix | 5 | easy-medium |
| algorithm | 5 | easy-hard |
| code_generation | 5 | medium-hard |
| data_structure | 3 | medium-hard |
| shell | 2 | easy |

## Output Example

```
============================================================
EVALUATION RESULTS
============================================================
Model:  Qwen3-Coder-30B-A3B-Q3_K_XL
Server: http://localhost:8080/v1
------------------------------------------------------------
Pass:   18/25 (72.0%)
Avg PP: 4.23s
Avg TG: 25.1 t/s
------------------------------------------------------------

By Category:
  python_basic         5/5 (100%) ████████████████████
  bug_fix              4/5 (80%)  ████████████████░░░░
  algorithm            3/5 (60%)  ████████████░░░░░░░░
  code_generation      3/5 (60%)  ████████████░░░░░░░░
  data_structure       2/3 (67%)  █████████████░░░░░░░
  shell                1/2 (50%)  ██████████░░░░░░░░░░
============================================================
```

## API Compatibility

Works with any OpenAI-compatible API:
- llama.cpp server (`/v1/chat/completions`)
- vLLM
- Ollama
- text-generation-webui
- Any OpenAI-compatible endpoint

## How It Works

1. Sends each coding prompt to the server
2. Extracts generated code (handles markdown fences)
3. Runs the code with test cases
4. Reports pass/fail, timing, and tokens/second

## Adding Custom Tasks

Edit `eval_harness.py` and add to the `TASKS` list:

```python
Task(
    id="my_001",
    name="My Custom Task",
    category="my_category",
    prompt="Write a function that...",
    test_code="from solution import my_func\nassert my_func(1) == 2\nprint('PASS')",
    expected_output="PASS",
    difficulty="medium",
)
```

## License

MIT
