import json
from pathlib import Path

def test_package_import():
    import veyron
    assert veyron.__version__ == "1.0.0"

def test_synthetic_benchmark():
    from veyron.benchmark import run_benchmark
    result = run_benchmark()
    assert result["accuracy"] == 1.0
    assert all(result["checks"].values())

def test_fingerprint_determinism():
    import torch, tempfile
    from veyron.checkpoint import load_checkpoint
    from veyron.fingerprint import model_fingerprint
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "a.pt"
        torch.save({"x": torch.arange(12).reshape(3,4).float()}, p)
        r1 = load_checkpoint(p)
        r2 = load_checkpoint(p)
        assert model_fingerprint(r1) == model_fingerprint(r2)
