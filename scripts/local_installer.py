#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Unified macOS local engine onboarding & resumable .gturbo installer/verifier
# for dgem (targeting drumih/turbo-fieldfare Apache-2.0 via ghchinoy/turbo-fieldfare
# and mmastrac/diffgemma).
"""Unified macOS onboarding, auto-profile detection, and resumable .gturbo installer.

Features:
  --profile           Detect OS, Apple Silicon arch, RAM tier (slots=16|128), and install status
  --verify-install    Cryptographically verify all files & sizes in <model.gturbo>/manifest.json
                      (plus TurboFieldfareRepack --verify-install --input-gturbo when available)
  --resume            Run or resume shard-by-shard BF16 -> .gturbo repack via <out>.partial
                      with HF_HUB_DISABLE_XET=1 for >5 GB macOS Hugging Face downloads
  --discard-partial   Cleanly remove <out>.partial staging directory without touching <out>
  --from-dgq <dir>    Inspect an existing diffgemma .dgq installation and plan/run migration
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_HF_REPO = "google/diffusiongemma-26B-A4B-it"
DEFAULT_HF_REVISION = "cd40195554d3cfcb56f34b9adfb66efc790ed5b6"
DEFAULT_GTURBO_DIR = "model/diffgemma.gturbo"
DEFAULT_DGQ_DIR = "model/diffgemma-26b-a4b-it-q4"
DEFAULT_FORK_SRC = "../turbo-fieldfare-dgem"
PARTIAL_STATE_FILE = ".repack_state.json"


def _detect_os_name() -> str:
    override = os.environ.get("DGEM_OS_OVERRIDE", "").strip()
    return override if override else platform.system()


def _detect_is_apple_silicon(os_name: str) -> bool:
    if os_name != "Darwin":
        return False
    arch_override = os.environ.get("DGEM_ARCH_OVERRIDE", "").strip()
    if arch_override:
        return arch_override == "arm64"
    if platform.machine() == "arm64":
        return True
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "hw.optional.arm64"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        return out == "1"
    except (OSError, subprocess.SubprocessError):
        return False


def _detect_macos_version(os_name: str) -> tuple[str, int]:
    if os_name != "Darwin":
        return "", 0
    raw = os.environ.get("DGEM_MACOS_VERSION_OVERRIDE", "").strip()
    if not raw:
        env = dict(os.environ, SYSTEM_VERSION_COMPAT="0")
        try:
            raw = subprocess.check_output(
                ["sw_vers", "-productVersion"], text=True, env=env, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return "", 0
    head = raw.split(".", 1)[0]
    try:
        major = int(head, 10)
    except ValueError:
        major = 0
    return raw, major


def _detect_ram_bytes() -> int:
    override_gb = os.environ.get("DGEM_RAM_GB_OVERRIDE", "").strip()
    if override_gb:
        return int(float(override_gb) * (1024 ** 3))
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        return int(out, 10)
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def recommend_slots(ram_bytes: int) -> int:
    """Bimodal cache-slot rule: 16 on <=16 GB (<22 GiB), 128 on >=24 GB (>=22 GiB)."""
    if ram_bytes <= 0:
        return 16
    gib = ram_bytes / (1024 ** 3)
    return 128 if gib >= 22.0 else 16


def slots_warning(slots: int) -> str | None:
    if slots in (32, 64):
        return (
            f"Warning: LOCAL_SLOTS={slots} falls in the cache-thrashing band; "
            "prefer 16 (8/16 GB Macs, ~2.5 GiB combined) or 128 (24/32 GB Macs, ~11.5 GiB combined)."
        )
    return None


def find_probe_binary(src_dir: str) -> str | None:
    env_bin = os.environ.get("TURBO_FIELDFARE_BIN", "").strip()
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin
    on_path = shutil.which("TurboFieldfareDiffusionProbe")
    if on_path:
        return on_path
    cand = Path(src_dir) / ".build" / "release" / "TurboFieldfareDiffusionProbe"
    if cand.is_file() and os.access(cand, os.X_OK):
        return str(cand)
    return None


def find_repack_binary(src_dir: str) -> str | None:
    env_bin = os.environ.get("TURBO_FIELDFARE_REPACK_BIN", "").strip()
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin
    on_path = shutil.which("TurboFieldfareRepack")
    if on_path:
        return on_path
    cand = Path(src_dir) / ".build" / "release" / "TurboFieldfareRepack"
    if cand.is_file() and os.access(cand, os.X_OK):
        return str(cand)
    return None


def find_gturbo_dir(src_dir: str, explicit_dir: str = "") -> str | None:
    candidates = [
        explicit_dir,
        os.environ.get("TURBO_FIELDFARE_MODEL_DIR", "").strip(),
        DEFAULT_GTURBO_DIR,
        str(Path(src_dir) / "scratch" / "diffgemma.gturbo"),
    ]
    for cand in candidates:
        if cand and (Path(cand) / "manifest.json").is_file():
            return cand
    return None


def detect_profile(model_dir: str = "", dgq_dir: str = "") -> dict[str, Any]:
    """Detect host macOS/RAM profile, recommended local engine, slots, and artifact status."""
    os_name = _detect_os_name()
    is_arm64_mac = _detect_is_apple_silicon(os_name)
    macos_ver, macos_major = _detect_macos_version(os_name)
    ram_bytes = _detect_ram_bytes()
    ram_gib = round(ram_bytes / (1024 ** 3), 1) if ram_bytes > 0 else 0.0

    src_dir = os.environ.get("TURBO_FIELDFARE_SRC", DEFAULT_FORK_SRC)
    probe_bin = find_probe_binary(src_dir)
    repack_bin = find_repack_binary(src_dir)
    gturbo_found = find_gturbo_dir(src_dir, model_dir)
    dgq_path = Path(dgq_dir or os.environ.get("DIFFGEMMA_MODEL_DIR", DEFAULT_DGQ_DIR))
    dgq_found = str(dgq_path) if (dgq_path / "model.dgq.bin").is_file() else None

    requested_engine = os.environ.get("LOCAL_ENGINE", "auto").strip() or "auto"
    if requested_engine not in ("auto", "turbo-fieldfare", "diffgemma"):
        raise ValueError(
            f"unsupported LOCAL_ENGINE={requested_engine!r} (expected auto, turbo-fieldfare, or diffgemma)"
        )

    metal4_capable = is_arm64_mac and macos_major >= 26
    recommended_engine = "turbo-fieldfare" if metal4_capable else "diffgemma"
    if requested_engine in ("turbo-fieldfare", "diffgemma"):
        active_engine = requested_engine
        reason = f"explicit LOCAL_ENGINE={requested_engine}"
    elif metal4_capable and probe_bin and gturbo_found:
        active_engine = "turbo-fieldfare"
        reason = f"macOS {macos_ver} Apple Silicon (Metal 4) with probe & .gturbo installed"
    elif metal4_capable:
        active_engine = "diffgemma"
        reason = (
            f"macOS {macos_ver} Apple Silicon supports turbo-fieldfare, falling back to diffgemma "
            "until probe binary and .gturbo pack are installed"
        )
    elif is_arm64_mac and macos_major >= 15:
        active_engine = "diffgemma"
        reason = f"macOS {macos_ver} (Metal 3; turbo-fieldfare requires macOS 26+ Metal 4)"
    else:
        active_engine = "diffgemma"
        reason = f"non-macOS-26 Apple Silicon host ({os_name})"

    raw_slots = (
        os.environ.get("TURBO_FIELDFARE_SLOTS", "").strip()
        or os.environ.get("LOCAL_SLOTS", "").strip()
    )
    if raw_slots and raw_slots != "0":
        try:
            slots = int(raw_slots, 10)
        except ValueError as exc:
            raise ValueError(f"LOCAL_SLOTS/TURBO_FIELDFARE_SLOTS must be an integer, got {raw_slots!r}") from exc
        if slots <= 0:
            raise ValueError(f"LOCAL_SLOTS/TURBO_FIELDFARE_SLOTS must be > 0, got {slots}")
    else:
        slots = recommend_slots(ram_bytes)

    manifest_files = 0
    verified_receipt = False
    if gturbo_found:
        gturbo_root = Path(gturbo_found)
        verified_receipt = (gturbo_root / "verified-install.json").is_file()
        try:
            mf = json.loads((gturbo_root / "manifest.json").read_text(encoding="utf-8"))
            if isinstance(mf, dict) and isinstance(mf.get("files"), dict):
                manifest_files = len(mf["files"])
        except (OSError, json.JSONDecodeError):
            manifest_files = 0

    return {
        "os": os_name,
        "apple_silicon": is_arm64_mac,
        "macos_version": macos_ver,
        "macos_major": macos_major,
        "ram_gib": ram_gib,
        "requested_engine": requested_engine,
        "recommended_engine": recommended_engine,
        "active_engine": active_engine,
        "reason": reason,
        "slots": slots,
        "slots_warning": slots_warning(slots),
        "probe_bin": probe_bin,
        "repack_bin": repack_bin,
        "gturbo_dir": gturbo_found,
        "gturbo_manifest_files": manifest_files,
        "gturbo_verified_receipt": verified_receipt,
        "dgq_dir": dgq_found,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_gturbo_manifest(model_dir: Path) -> tuple[bool, list[str], int]:
    """Cryptographically verify all files & sizes declared in model_dir/manifest.json.

    Rejects empty manifests, path traversal entries, missing files, size mismatches,
    and SHA-256 digest mismatches.
    """
    errors: list[str] = []
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        return False, [f"missing manifest.json at {manifest_path}"], 0
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"invalid manifest.json: {exc}"], 0
    if not isinstance(manifest, dict):
        return False, ["manifest.json must be a JSON object"], 0
    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) == 0:
        return False, ["manifest.json has empty or missing 'files' map"], 0

    root_resolved = model_dir.resolve()
    verified = 0
    for rel, meta in sorted(files.items()):
        if not isinstance(rel, str) or not rel or os.path.isabs(rel):
            errors.append(f"invalid relative path in manifest: {rel!r}")
            continue
        target = (model_dir / rel).resolve()
        try:
            target.relative_to(root_resolved)
        except ValueError:
            errors.append(f"path traversal rejected in manifest: {rel!r}")
            continue
        if not target.is_file():
            errors.append(f"missing file: {rel}")
            continue
        if not isinstance(meta, dict):
            errors.append(f"invalid metadata for {rel}")
            continue
        expected_size = meta.get("size")
        if expected_size is not None:
            actual_size = target.stat().st_size
            if actual_size != int(expected_size):
                errors.append(f"size mismatch for {rel}: got {actual_size}, want {expected_size}")
                continue
        expected_sha = meta.get("sha256")
        if (
            not isinstance(expected_sha, str)
            or len(expected_sha) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in expected_sha)
        ):
            errors.append(f"missing/invalid sha256 for {rel}")
            continue
        actual_sha = sha256_file(target)
        if actual_sha.lower() != expected_sha.lower():
            errors.append(f"sha256 mismatch for {rel}: got {actual_sha}, want {expected_sha}")
            continue
        verified += 1

    return len(errors) == 0, errors, verified


def verify_install(model_dir: Path, repack_bin: str | None = None) -> int:
    """Verify .gturbo pack via built-in SHA-256 checker and TurboFieldfareRepack when present."""
    ok, errors, count = verify_gturbo_manifest(model_dir)
    if not ok:
        print(f"Verification FAILED for {model_dir} ({count} verified, {len(errors)} errors):", file=sys.stderr)
        for err in errors[:20]:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"  ✓ SHA-256 manifest verified: {count}/{count} files OK in {model_dir}", flush=True)

    if repack_bin and os.path.isfile(repack_bin) and os.access(repack_bin, os.X_OK):
        print(
            f"  -> Running native verifier: {repack_bin} --verify-install --input-gturbo {model_dir}",
            flush=True,
        )
        proc = subprocess.run(
            [repack_bin, "--verify-install", "--input-gturbo", str(model_dir)],
            check=False,
        )
        if proc.returncode != 0:
            print(f"Error: TurboFieldfareRepack --verify-install exited {proc.returncode}", file=sys.stderr)
            return proc.returncode
    return 0


def partial_dir_for(output_dir: Path) -> Path:
    return output_dir.parent / (output_dir.name + ".partial")


def discard_partial(output_dir: Path) -> int:
    pdir = partial_dir_for(output_dir)
    if pdir.exists():
        shutil.rmtree(pdir)
        print(f"==> Removed partial staging directory: {pdir}")
    else:
        print(f"==> No partial staging directory found at {pdir}")
    return 0


def build_hf_download_command(
    hf_dir: Path,
    repo_id: str = DEFAULT_HF_REPO,
    revision: str = DEFAULT_HF_REVISION,
) -> tuple[list[str], dict[str, str]]:
    """Build Hugging Face download command with HF_HUB_DISABLE_XET=1 for >5 GB macOS reliability."""
    cli = shutil.which("hf") or shutil.which("huggingface-cli") or "hf"
    cmd = [cli, "download", repo_id, "--revision", revision, "--local-dir", str(hf_dir)]
    env = dict(os.environ)
    env["HF_HUB_DISABLE_XET"] = "1"
    return cmd, env


def _load_partial_state(pdir: Path) -> dict[str, Any]:
    state_path = pdir / PARTIAL_STATE_FILE
    if state_path.is_file():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {"resident_done": False, "layers_done": []}


def _save_partial_state(pdir: Path, state: dict[str, Any]) -> None:
    state_path = pdir / PARTIAL_STATE_FILE
    tmp = pdir / (PARTIAL_STATE_FILE + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(state_path)


def _parse_resident_index(weights_bin: Path) -> tuple[bytes, int, list[dict[str, Any]]]:
    with open(weights_bin, "rb") as fh:
        hdr = fh.read(24)
        index_size, resident_size, entry_count = struct.unpack("<QQQ", hdr)
        fh.seek(0)
        index_region = fh.read(index_size)
    entries = []
    for i in range(entry_count):
        off = 24 + i * 72
        (
            name_off, name_len, dtype, reserved, file_off, size_bytes,
            s0, s1, s2, s3, scale_off, scale_size, bias_off, bias_size,
        ) = struct.unpack_from("<IHBBQQIIIIQQQQ", index_region, off)
        if reserved != 0:
            raise ValueError(f"Unexpected reserved byte {reserved} in resident index")
        name = index_region[name_off : name_off + name_len].decode("utf-8")
        entries.append(
            {
                "name": name,
                "dtype": dtype,
                "file_offset": file_off,
                "size_bytes": size_bytes,
                "shape": [x for x in (s0, s1, s2, s3) if x > 0],
                "scale_offset": scale_off,
                "scale_size": scale_size,
                "bias_offset": bias_off,
                "bias_size": bias_size,
            }
        )
    return index_region, index_size + resident_size, entries


def repack_bf16_resumable(
    hf_dir: Path,
    template_gturbo: Path,
    output_dir: Path,
    revision: str = DEFAULT_HF_REVISION,
    resume: bool = False,
    overwrite: bool = False,
    repack_bin: str | None = None,
) -> int:
    """Shard-by-shard BF16 -> .gturbo repack (~5 GB peak RAM) with atomic .partial & --resume."""
    if output_dir.exists() and not overwrite:
        print(f"Error: {output_dir} already exists (pass --overwrite or --verify-install).", file=sys.stderr)
        return 1

    pdir = partial_dir_for(output_dir)
    if pdir.exists() and not resume:
        print(
            f"Error: partial staging directory {pdir} exists. "
            "Pass --resume to continue or --discard-partial to start clean.",
            file=sys.stderr,
        )
        return 1

    required_inputs = [
        hf_dir / "model.safetensors.index.json",
        template_gturbo / "manifest.json",
        template_gturbo / "model_weights.bin",
        template_gturbo / "packed_experts" / "layout.json",
    ]
    missing = [str(p) for p in required_inputs if not p.is_file()]
    if missing:
        print("Error: missing required repack input file(s):", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        return 1

    try:
        import mlx.core as mx
        import numpy as np
        import torch
        from safetensors import safe_open
    except ImportError as exc:
        print(
            f"Error: repack requires mlx, numpy, torch, and safetensors ({exc}). "
            "Run with TURBO_FIELDFARE_PYTHON=/path/to/venv/bin/python.",
            file=sys.stderr,
        )
        return 1

    t_start = time.perf_counter()
    (pdir / "packed_experts").mkdir(parents=True, exist_ok=True)
    (pdir / "tokenizer").mkdir(parents=True, exist_ok=True)
    state = _load_partial_state(pdir) if resume else {"resident_done": False, "layers_done": []}
    layers_done: set[int] = set(int(x) for x in state.get("layers_done", []))

    weight_map = json.loads((hf_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    layout = json.loads((template_gturbo / "packed_experts" / "layout.json").read_text(encoding="utf-8"))
    tpl_manifest = json.loads((template_gturbo / "manifest.json").read_text(encoding="utf-8"))
    index_region, total_weights_bytes, resident_entries = _parse_resident_index(
        template_gturbo / "model_weights.bin"
    )

    shard_cache: dict[str, Any] = {}

    def _load_bf16(hf_name: str) -> Any:
        shard_name = weight_map[hf_name]
        if shard_name not in shard_cache:
            shard_cache.clear()
            shard_cache[shard_name] = safe_open(str(hf_dir / shard_name), framework="pt", device="cpu")
        pt_t = shard_cache[shard_name].get_tensor(hf_name)
        if pt_t.dtype == torch.bfloat16:
            return mx.array(pt_t.view(torch.uint16).numpy()).view(mx.bfloat16)
        return mx.array(pt_t.float().numpy()).astype(mx.bfloat16)

    def _mx_bytes(arr: Any, expected_dtype: str) -> bytes:
        if expected_dtype == "BF16":
            if arr.dtype != mx.bfloat16:
                arr = arr.astype(mx.bfloat16)
            u16 = arr.view(mx.uint16)
            mx.eval(u16)
            return np.array(u16, copy=False).tobytes()
        if expected_dtype == "U32":
            if arr.dtype != mx.uint32:
                arr = arr.astype(mx.uint32)
            mx.eval(arr)
            return np.array(arr, copy=False).tobytes()
        raise ValueError(f"Unsupported dtype: {expected_dtype}")

    out_weights = pdir / "model_weights.bin"
    if state.get("resident_done") and out_weights.is_file() and out_weights.stat().st_size == total_weights_bytes:
        print("  [resident] resuming: model_weights.bin already complete", flush=True)
    else:
        tmp_weights = pdir / "model_weights.bin.tmp"
        with open(tmp_weights, "wb") as wf:
            wf.truncate(total_weights_bytes)
            wf.seek(0)
            wf.write(index_region)
            for idx, entry in enumerate(resident_entries):
                prefix = "language_model.model."
                if not entry["name"].startswith(prefix):
                    raise ValueError(f"Unexpected resident tensor name: {entry['name']}")
                hf_name = "model.decoder." + entry["name"][len(prefix) :]
                arr = _load_bf16(hf_name)
                if entry["scale_size"] == 0:
                    raw = _mx_bytes(arr, "BF16")
                    wf.seek(entry["file_offset"])
                    wf.write(raw)
                else:
                    numel = 1
                    for dim in entry["shape"]:
                        numel *= dim
                    bits = (entry["size_bytes"] * 8) // numel
                    w_q, scales, biases = mx.quantize(arr, group_size=64, bits=bits, mode="affine")
                    wf.seek(entry["file_offset"])
                    wf.write(_mx_bytes(w_q, "U32"))
                    wf.seek(entry["scale_offset"])
                    wf.write(_mx_bytes(scales, "BF16"))
                    wf.seek(entry["bias_offset"])
                    wf.write(_mx_bytes(biases, "BF16"))
                if (idx + 1) % 100 == 0 or idx + 1 == len(resident_entries):
                    print(f"  [resident] {idx + 1}/{len(resident_entries)} written", flush=True)
        tmp_weights.replace(out_weights)
        state["resident_done"] = True
        _save_partial_state(pdir, state)

    experts_per_layer = layout["expertsPerLayer"]
    expert_stride = layout["expertStride"]
    total_layers = len(layout["layers"])
    for layer_idx in range(total_layers):
        layer_path = pdir / "packed_experts" / f"layer_{layer_idx:02d}.bin"
        if layer_idx in layers_done and layer_path.is_file() and layer_path.stat().st_size == experts_per_layer * expert_stride:
            print(f"  [layer {layer_idx:02d}/{total_layers - 1}] resuming: already written", flush=True)
            continue
        t_layer = time.perf_counter()
        gate_up = _load_bf16(f"model.decoder.layers.{layer_idx}.experts.gate_up_proj")
        down = _load_bf16(f"model.decoder.layers.{layer_idx}.experts.down_proj")
        gate = gate_up[:, :704, :]
        up = gate_up[:, 704:, :]
        g_w, g_s, g_b = mx.quantize(gate, group_size=64, bits=4, mode="affine")
        u_w, u_s, u_b = mx.quantize(up, group_size=64, bits=4, mode="affine")
        d_w, d_s, d_b = mx.quantize(down, group_size=64, bits=4, mode="affine")
        mx.eval(g_w, g_s, g_b, u_w, u_s, u_b, d_w, d_s, d_b)
        np_map = {
            "gate": np.array(g_w, copy=False),
            "gate_scales": np.array(g_s.view(mx.uint16), copy=False),
            "gate_biases": np.array(g_b.view(mx.uint16), copy=False),
            "up": np.array(u_w, copy=False),
            "up_scales": np.array(u_s.view(mx.uint16), copy=False),
            "up_biases": np.array(u_b.view(mx.uint16), copy=False),
            "down": np.array(d_w, copy=False),
            "down_scales": np.array(d_s.view(mx.uint16), copy=False),
            "down_biases": np.array(d_b.view(mx.uint16), copy=False),
        }
        tmp_layer = pdir / "packed_experts" / f"layer_{layer_idx:02d}.bin.tmp"
        with open(tmp_layer, "wb") as lf:
            lf.truncate(experts_per_layer * expert_stride)
            for exp_spec in layout["layers"][layer_idx]["experts"]:
                e_idx = exp_spec["expert"]
                base_off = exp_spec["offset"]
                for tkey, tmeta in exp_spec["tensors"].items():
                    lf.seek(base_off + tmeta["offset"])
                    lf.write(np_map[tkey][e_idx].tobytes())
        tmp_layer.replace(layer_path)
        layers_done.add(layer_idx)
        state["layers_done"] = sorted(layers_done)
        _save_partial_state(pdir, state)
        print(f"  [layer {layer_idx:02d}/{total_layers - 1}] wrote {layer_path.name} in {time.perf_counter() - t_layer:.2f}s", flush=True)

    shutil.copy2(template_gturbo / "packed_experts" / "layout.json", pdir / "packed_experts" / "layout.json")
    for tok_file in (template_gturbo / "tokenizer").iterdir():
        if tok_file.is_file():
            hf_cand = hf_dir / tok_file.name
            shutil.copy2(hf_cand if hf_cand.exists() else tok_file, pdir / "tokenizer" / tok_file.name)

    manifest = dict(tpl_manifest)
    manifest["modelID"] = DEFAULT_HF_REPO
    manifest["sourceSnapshotHash"] = revision
    manifest["files"] = {
        rel: {"sha256": sha256_file(pdir / rel), "size": (pdir / rel).stat().st_size}
        for rel in sorted(tpl_manifest["files"].keys())
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Remove resume bookkeeping file before verification & atomic promotion.
    state_file = pdir / PARTIAL_STATE_FILE
    if state_file.exists():
        state_file.unlink()

    rc = verify_install(pdir, repack_bin=repack_bin)
    if rc != 0:
        return rc

    if output_dir.exists():
        shutil.rmtree(output_dir)
    pdir.replace(output_dir)
    print(f"==> Verified .gturbo pack installed at {output_dir} in {time.perf_counter() - t_start:.1f}s")
    return 0


def inspect_from_dgq(dgq_dir: Path, output_dir: Path) -> int:
    """Migration helper for existing diffgemma .dgq users moving to .gturbo."""
    dgq_bin = dgq_dir / "model.dgq.bin"
    if not dgq_bin.is_file():
        print(f"Error: no diffgemma pack found at {dgq_bin}", file=sys.stderr)
        return 1
    size_gib = dgq_bin.stat().st_size / (1024 ** 3)
    has_tok = (dgq_dir / "tokenizer.json").is_file()
    cmd, _ = build_hf_download_command(Path("model/diffusiongemma-bf16"))
    print(f"==> Found existing diffgemma .dgq pack: {dgq_dir} ({size_gib:.2f} GiB)")
    print(f"    Tokenizer present: {'yes' if has_tok else 'no'} (existing .dgq pack will NOT be modified)")
    print("")
    print("Why official BF16 shard-by-shard repack is recommended over re-quantizing .dgq:")
    print("  - Avoids double-quantizing .dgq q4_block experts (preserves full 5-suite T1 parity).")
    print("  - Runs in ~75 s at ~5 GB peak RAM and shrinks disk footprint from ~18.8 GiB -> 13.3 GiB.")
    print("")
    print("Migration commands (resumable, HF_HUB_DISABLE_XET=1 enforced):")
    print(f"  1. HF_HUB_DISABLE_XET=1 {' '.join(cmd)}")
    print(
        f"  2. python3 scripts/local_installer.py --resume --hf-dir model/diffusiongemma-bf16 "
        f"--template-gturbo <gemma4.gturbo> --output {output_dir}"
    )
    print(f"  3. python3 scripts/local_installer.py --verify-install --output {output_dir}")
    return 0


def print_profile(prof: dict[str, Any], compact: bool = False) -> None:
    if compact:
        if prof["gturbo_dir"]:
            if prof.get("gturbo_verified_receipt"):
                pack_status = f"verified ({prof['gturbo_manifest_files']} files) at {prof['gturbo_dir']}"
            else:
                pack_status = (
                    f"manifest present ({prof['gturbo_manifest_files']} files; run `make download` to verify) "
                    f"at {prof['gturbo_dir']}"
                )
        elif prof["dgq_dir"]:
            pack_status = f".dgq present at {prof['dgq_dir']}"
        else:
            pack_status = "no local pack found"
        print(
            f"  • Host profile:      {prof['os']} {prof['macos_version'] or ''} "
            f"({'Apple Silicon' if prof['apple_silicon'] else 'non-arm64'}, {prof['ram_gib']:.0f} GiB RAM)"
        )
        print(
            f"  • Active engine:     {prof['active_engine']} "
            f"(requested={prof['requested_engine']}, slots={prof['slots']})"
        )
        print(f"  • Model pack:        {pack_status}")
        if prof["slots_warning"]:
            print(f"  ! {prof['slots_warning']}")
        return

    print("=== dgem Local macOS Onboarding Profile ===")
    print(f"  OS / Arch:           {prof['os']} {prof['macos_version'] or '(n/a)'} (Apple Silicon: {prof['apple_silicon']})")
    print(f"  Unified RAM:         {prof['ram_gib']:.1f} GiB")
    print(f"  Recommended Engine:  {prof['recommended_engine']} (active: {prof['active_engine']})")
    print(f"  Reason:              {prof['reason']}")
    print(f"  Expert Cache Slots:  {prof['slots']} (bimodal rule: 16 for <=16 GB, 128 for >=24 GB)")
    if prof["slots_warning"]:
        print(f"  Warning:             {prof['slots_warning']}")
    print(f"  Probe Binary:        {prof['probe_bin'] or 'not installed'}")
    print(f"  Repack Verifier:     {prof['repack_bin'] or 'not installed (built-in Python SHA-256 verifier active)'}")
    print(f"  .gturbo Pack:        {prof['gturbo_dir'] or 'not installed'} ({prof['gturbo_manifest_files']} manifest files)")
    print(f"  .dgq Pack:           {prof['dgq_dir'] or 'not installed'}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Unified macOS onboarding, auto-profile detection, and resumable .gturbo installer."
    )
    ap.add_argument("--profile", action="store_true", help="Print detected macOS/RAM profile and install status")
    ap.add_argument("--compact", action="store_true", help="Compact profile summary for make local-status")
    ap.add_argument("--json", action="store_true", help="Emit profile as JSON")
    ap.add_argument("--verify-install", action="store_true", help="Verify SHA-256 manifest for a .gturbo pack")
    ap.add_argument("--discard-partial", action="store_true", help="Remove <output>.partial staging directory")
    ap.add_argument("--resume", action="store_true", help="Run or resume shard-by-shard BF16 -> .gturbo repack")
    ap.add_argument("--overwrite", action="store_true", help="Allow replacing an existing output directory")
    ap.add_argument("--download-hf", action="store_true", help="Download official HF BF16 snapshot with HF_HUB_DISABLE_XET=1 before repacking")
    ap.add_argument("--hf-dir", default="model/diffusiongemma-bf16", help="Local HF BF16 snapshot directory")
    ap.add_argument("--template-gturbo", default="", help="Stock gemma4.gturbo template directory for binary index offsets")
    ap.add_argument("--from-dgq", default="", help="Existing diffgemma .dgq directory to inspect for migration")
    ap.add_argument("--output", "--input-gturbo", dest="output", default="", help="Target .gturbo directory")
    ap.add_argument("--revision", default=DEFAULT_HF_REVISION, help="Pinned HF revision for official DiffusionGemma weights")
    args = ap.parse_args(argv)

    src_dir = os.environ.get("TURBO_FIELDFARE_SRC", DEFAULT_FORK_SRC)
    repack_bin = find_repack_binary(src_dir)
    out_dir = Path(args.output or os.environ.get("TURBO_FIELDFARE_MODEL_DIR", DEFAULT_GTURBO_DIR))

    if args.discard_partial:
        return discard_partial(out_dir)

    if args.verify_install:
        resolved = find_gturbo_dir(src_dir, args.output)
        target = Path(resolved) if resolved else out_dir
        return verify_install(target, repack_bin=repack_bin)

    if args.from_dgq:
        return inspect_from_dgq(Path(args.from_dgq), out_dir)

    if args.resume or args.download_hf:
        hf_dir = Path(args.hf_dir)
        if args.download_hf:
            cmd, env = build_hf_download_command(hf_dir, revision=args.revision)
            print(f"==> Downloading {DEFAULT_HF_REPO} (HF_HUB_DISABLE_XET=1) into {hf_dir}...")
            proc = subprocess.run(cmd, env=env, check=False)
            if proc.returncode != 0:
                return proc.returncode
        if not args.template_gturbo:
            print("Error: --template-gturbo <gemma4.gturbo> is required for --resume repack.", file=sys.stderr)
            return 2
        return repack_bf16_resumable(
            hf_dir=hf_dir,
            template_gturbo=Path(args.template_gturbo),
            output_dir=out_dir,
            revision=args.revision,
            resume=args.resume,
            overwrite=args.overwrite,
            repack_bin=repack_bin,
        )

    prof = detect_profile(model_dir=args.output)
    if args.json:
        print(json.dumps(prof, indent=2))
    else:
        print_profile(prof, compact=args.compact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
