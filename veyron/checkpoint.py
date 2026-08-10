from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import hashlib

@dataclass
class TensorRecord:
    name: str
    shape: tuple[int, ...]
    dtype: str
    numel: int
    stats: dict
    fingerprint: str
    spectrum: dict | None = None

class CheckpointError(RuntimeError):
    pass

def _numel(shape):
    n = 1
    for x in shape:
        n *= int(x)
    return n

def _torch_stats(value):
    import torch
    t = value.detach().float().cpu()
    if t.numel() == 0:
        return {"min": None, "max": None, "mean": None, "std": None,
                "l1": None, "l2": None, "sparsity": None,
                "q01": None, "q50": None, "q99": None}
    finite = torch.isfinite(t)
    if not bool(finite.all()):
        t = t[finite]
    if t.numel() == 0:
        return {"min": None, "max": None, "mean": None, "std": None,
                "l1": None, "l2": None, "sparsity": None,
                "q01": None, "q50": None, "q99": None}
    return {
        "min": float(t.min()),
        "max": float(t.max()),
        "mean": float(t.mean()),
        "std": float(t.std(unbiased=False)),
        "l1": float(t.abs().sum()),
        "l2": float(torch.linalg.vector_norm(t)),
        "sparsity": float((t == 0).float().mean()),
        "q01": float(torch.quantile(t, 0.01)),
        "q50": float(torch.quantile(t, 0.50)),
        "q99": float(torch.quantile(t, 0.99)),
    }

def _fingerprint(value):
    import torch
    t = value.detach().float().cpu().contiguous()
    raw = t.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()

def _spectrum(value):
    import torch
    t = value.detach().float().cpu()
    if t.ndim != 2 or min(t.shape) < 2:
        return None
    # Keep V1 bounded for huge tensors.
    if t.numel() > 4_000_000:
        scale = max(1, int((t.numel() / 4_000_000) ** 0.5))
        t = t[::scale, ::scale]
    try:
        s = torch.linalg.svdvals(t)
        if s.numel() == 0:
            return None
        s = s.cpu()
        total = float((s ** 2).sum())
        top = min(16, s.numel())
        energy = float((s[:top] ** 2).sum() / total) if total else None
        return {
            "rank_estimate": int((s > (s.max() * 1e-6)).sum()),
            "top_singular_values": [float(x) for x in s[:top]],
            "top16_energy_ratio": energy,
            "max_singular": float(s.max()),
            "min_singular": float(s.min()),
        }
    except Exception:
        return None

def _records_from_mapping(mapping):
    records = []
    for name, value in mapping.items():
        if not hasattr(value, "shape"):
            continue
        try:
            shape = tuple(int(x) for x in value.shape)
            records.append(TensorRecord(
                name=str(name),
                shape=shape,
                dtype=str(getattr(value, "dtype", "unknown")),
                numel=_numel(shape),
                stats=_torch_stats(value),
                fingerprint=_fingerprint(value),
                spectrum=_spectrum(value),
            ))
        except Exception:
            continue
    return records

def checkpoint_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def load_checkpoint(path):
    path = Path(path)
    if not path.exists():
        raise CheckpointError(f"Checkpoint does not exist: {path}")
    suffix = path.suffix.lower()

    if suffix == ".safetensors":
        try:
            from safetensors import safe_open
        except ImportError as exc:
            raise CheckpointError("Install safetensors first.") from exc
        records = []
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for name in f.keys():
                records.extend(_records_from_mapping({name: f.get_tensor(name)}))
        return records

    if suffix in {".pt", ".pth", ".bin"}:
        try:
            import torch
        except ImportError as exc:
            raise CheckpointError("PyTorch is required for .pt/.pth/.bin.") from exc
        try:
            obj = torch.load(str(path), map_location="cpu", weights_only=True)
        except TypeError:
            obj = torch.load(str(path), map_location="cpu")
        if isinstance(obj, dict):
            for key in ("state_dict", "model", "module"):
                if isinstance(obj.get(key), dict):
                    return _records_from_mapping(obj[key])
            return _records_from_mapping(obj)
        raise CheckpointError("Checkpoint does not contain a recognizable state dict.")

    raise CheckpointError(f"Unsupported format: {suffix}")
