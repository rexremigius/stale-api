"""dtype selection for the open-model backends. No GPU or torch needed."""

from stale_api.lm import resolve_dtype


def test_t4_falls_back_to_float16(capsys):
    assert resolve_dtype(None, "bfloat16", "cuda", (7, 5), "Tesla T4") == "float16"
    assert "Tesla T4" in capsys.readouterr().err


def test_numbered_cuda_device_is_checked_too():
    assert resolve_dtype(None, "bfloat16", "cuda:0", (7, 5), "Tesla T4") == "float16"


def test_ampere_and_newer_keep_bfloat16():
    assert resolve_dtype(None, "bfloat16", "cuda", (8, 0)) == "bfloat16"  # A100
    assert resolve_dtype(None, "bfloat16", "cuda", (8, 9)) == "bfloat16"  # L4
    assert resolve_dtype(None, "bfloat16", "cuda", (9, 0)) == "bfloat16"  # H100


def test_explicit_dtype_always_wins():
    assert resolve_dtype("bfloat16", "bfloat16", "cuda", (7, 5)) == "bfloat16"
    assert resolve_dtype("float16", "bfloat16", "mps") == "float16"


def test_cpu_and_mps_defaults():
    assert resolve_dtype(None, "bfloat16", "cpu") == "float32"
    assert resolve_dtype(None, "bfloat16", "mps") == "bfloat16"
