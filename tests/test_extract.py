from stale_api.extract import extract_code


def test_single_fence():
    code, how = extract_code("Here you go:\n```python\ndef f():\n    return 1\n```\nDone.", ["f"])
    assert code == "def f():\n    return 1\n" and how == "fenced_match"


def test_picks_block_defining_required_names_with_imports():
    text = (
        "```python\nimport pandas as pd\n```\n"
        "Then:\n```python\ndef add_row(df, row):\n    return pd.concat([df])\n```\n"
        "Usage:\n```python\nprint(add_row(df, {}))\n```\n"
    )
    code, how = extract_code(text, ["add_row"])
    assert "import pandas" in code and "print(" not in code
    assert how == "fenced_match+imports"


def test_joins_blocks_when_none_defines_everything():
    text = "```python\ndef a():\n    pass\n```\n```py\ndef b():\n    pass\n```"
    code, how = extract_code(text, ["a", "b"])
    assert "def a" in code and "def b" in code and how == "fenced_joined"


def test_ignores_non_python_fences():
    text = "```bash\npip install pandas\n```\n```python\ndef f():\n    pass\n```"
    code, _ = extract_code(text, ["f"])
    assert "pip install" not in code


def test_strips_think_block():
    text = "<think>```python\ndef f(): return 'old'\n```</think>\n```python\ndef f():\n    return 'new'\n```"
    code, _ = extract_code(text, ["f"])
    assert "'new'" in code and "'old'" not in code


def test_unterminated_fence():
    code, _ = extract_code("```python\ndef f():\n    return 1\n", ["f"])
    assert "def f" in code


def test_raw_code_without_fences():
    code, how = extract_code("import numpy as np\n\ndef f():\n    return np.zeros(1)\n", ["f"])
    assert how == "raw" and "def f" in code


def test_raw_trimmed_prose():
    code, how = extract_code("Sure! Here it is.\ndef f():\n    return 1\n", ["f"])
    assert how == "raw_trimmed" and code.startswith("def f")


def test_empty():
    assert extract_code("", ["f"]) == (None, "empty")
    assert extract_code(None, ["f"]) == (None, "empty")
