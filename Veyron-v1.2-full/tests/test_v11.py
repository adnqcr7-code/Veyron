from pathlib import Path

from veyron.blind_score import score_architecture
from veyron.blind_test import _is_url
from veyron.checkpoint import CheckpointError, load_checkpoint


def test_hf_url_detection():
    assert _is_url("https://huggingface.co/gpt2")


def test_missing_architecture_prediction_is_a_scored_miss():
    result = score_architecture([], {"available": True, "architecture_family": "transformer-like",
                                     "layers": 2, "hidden_size": 64})
    assert result["status"] == "SCORED"
    assert result["accuracy"] == 0.0


def test_unknown_checkpoint_suffix_is_rejected(tmp_path):
    path = tmp_path / "model.unknown"
    path.write_bytes(b"not a checkpoint")
    try:
        load_checkpoint(path)
    except CheckpointError as exc:
        assert "Unsupported format" in str(exc)
    else:
        raise AssertionError("unsupported format was accepted")
