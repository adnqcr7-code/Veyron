from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import hashlib

_DEVICE = None

def get_device():
    """Resolve compute device once per process. CUDA > MPS > CPU.
    Fingerprinting always runs on CPU regardless -- SHA256 must be
    reproducible byte-for-byte and GPU float reduction order can vary."""
    global _DEVICE
    if _DEVICE is not None:
        return _DEVICE
    import torch
    if torch.cuda.is_available():
        _DEVICE = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        _DEVICE = torch.device("mps")
    else:
        _DEVICE = torch.device("cpu")
    return _DEVICE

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

def _torch_stats(value, max_samples=1_000_000):
    import torch
    device = get_device()
    t = value.detach().float().to(device, non_blocking=True).reshape(-1)
    # Exact reductions on a 70B checkpoint are not a useful default.  A
    # deterministic stride keeps reports reproducible while bounding memory/time.
    if t.numel() > max_samples:
        step = (t.numel() + max_samples - 1) // max_samples
        t = t[::step]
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
    # Deliberately CPU + float32 + contiguous: SHA256 must be reproducible
    # byte-for-byte across machines/devices, and GPU op ordering can
    # introduce nondeterministic rounding in reductions feeding into this.
    t = value.detach().float().cpu().contiguous()
    raw = t.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()

def _spectrum(value):
    import torch
    device = get_device()
    t = value.detach().float().to(device, non_blocking=True)
    if t.ndim != 2 or min(t.shape) < 2:
        return None
    # SVD grows rapidly; use a deterministic <=512x512 view.
    if t.numel() > 262_144:
        scale = max(1, int((t.numel() / 262_144) ** 0.5))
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


def _records_from_mapping(mapping, *, show_progress=True):
    import sys, time
    records = []
    items = list(mapping.items())
    total = len(items)
    last_print = time.monotonic()
    for i, (name, value) in enumerate(items):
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
        # Large tensors (e.g. wte/lm_head, SVD on big matrices) can each take
        # real time -- print periodically so a long run doesn't look hung.
        now = time.monotonic()
        if show_progress and (now - last_print > 2.0 or i == total - 1):
            print(f"      analyzing tensors: {i + 1}/{total}", file=sys.stderr)
            last_print = now
    return records

def checkpoint_sha256(path):
    path = Path(path)
    if path.is_dir():
        h = hashlib.sha256()
        for child in sorted(p for p in path.rglob("*") if p.is_file()):
            h.update(str(child.relative_to(path)).replace("\\", "/").encode())
            h.update(checkpoint_sha256(child).encode())
        return h.hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def _load_safetensors(path):
    from safetensors import safe_open
    import sys, time
    records = []
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        total = len(keys)
        last_print = time.monotonic()
        for i, name in enumerate(keys):
            records.extend(_records_from_mapping({name: f.get_tensor(name)}, show_progress=False))
            now = time.monotonic()
            if now - last_print > 2.0 or i == total - 1:
                print(f"      analyzing tensors: {i + 1}/{total}", file=sys.stderr)
                last_print = now
    return records


def _load_sharded_safetensors(index_path):
    index = json.loads(Path(index_path).read_text(encoding="utf-8"))
    weights = index.get("weight_map")
    if not isinstance(weights, dict):
        raise CheckpointError(f"Invalid safetensors index: {index_path}")
    records = []
    for shard in sorted(set(weights.values())):
        shard_path = Path(index_path).parent / shard
        if not shard_path.exists():
            raise CheckpointError(f"Shard listed in index is missing: {shard_path}")
        records.extend(_load_safetensors(shard_path))
    return records


def load_checkpoint(path, *, allow_unsafe_pickle=False):
    path = Path(path)
    if not path.exists():
        raise CheckpointError(f"Checkpoint does not exist: {path}")
    if path.is_dir():
        indexes = sorted(path.glob("*.safetensors.index.json"))
        if indexes:
            return _load_sharded_safetensors(indexes[0])
        candidates = sorted(path.glob("*.safetensors"))
        if len(candidates) == 1:
            return _load_safetensors(candidates[0])
        raise CheckpointError("Directory must contain one .safetensors file or a safetensors index.")
    if path.name.endswith(".safetensors.index.json"):
        return _load_sharded_safetensors(path)
    suffix = path.suffix.lower()

    if suffix == ".safetensors":
        try:
            from safetensors import safe_open
        except ImportError as exc:
            raise CheckpointError("Install safetensors first.") from exc
        return _load_safetensors(path)

    if suffix in {".pt", ".pth", ".bin"}:
        try:
            import torch
        except ImportError as exc:
            raise CheckpointError("PyTorch is required for .pt/.pth/.bin.") from exc
        try:
            obj = torch.load(str(path), map_location="cpu", weights_only=True)
        except TypeError as exc:
            if not allow_unsafe_pickle:
                raise CheckpointError(
                    "This PyTorch version cannot safely load legacy pickle checkpoints. "
                    "Use safetensors or explicitly opt in with --allow-unsafe-pickle for a trusted file."
                ) from exc
            obj = torch.load(str(path), map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            for key in ("state_dict", "model", "module"):
                if isinstance(obj.get(key), dict):
                    return _records_from_mapping(obj[key])
            return _records_from_mapping(obj)
        raise CheckpointError("Checkpoint does not contain a recognizable state dict.")

    raise CheckpointError(f"Unsupported format: {suffix}")
