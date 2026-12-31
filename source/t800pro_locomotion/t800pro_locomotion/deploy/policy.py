# Copyright (c) 2026, T800Pro Locomotion Contributors.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runtimes for policies exported by ``scripts/play.py`` (ONNX / TorchScript)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class OnnxPolicy:
    """Deterministic ONNX actor executed with ONNX Runtime on CPU."""

    def __init__(self, path: Path | str):
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - optional runtime dependency
            raise ImportError(
                "onnxruntime is required to run .onnx policies. Install it in a separate "
                "Sim2Sim environment with: python -m pip install onnxruntime"
            ) from exc
        self.path = str(path)
        self.session = ort.InferenceSession(self.path, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(f"expected one input and one output, got {len(inputs)} / {len(outputs)}")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

    def act(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32).reshape(1, -1)
        out = self.session.run([self.output_name], {self.input_name: obs})[0]
        return np.asarray(out[0], dtype=np.float64)


class TorchScriptPolicy:
    """Deterministic TorchScript actor executed with CPU PyTorch."""

    def __init__(self, path: Path | str):
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - optional runtime dependency
            raise ImportError("PyTorch is required to run .pt TorchScript policies.") from exc
        self._torch = torch
        self.path = str(path)
        self.model = torch.jit.load(self.path, map_location="cpu").eval()

    def act(self, observation: np.ndarray) -> np.ndarray:
        tensor = self._torch.as_tensor(np.asarray(observation, dtype=np.float32)).unsqueeze(0)
        with self._torch.inference_mode():
            return self.model(tensor)[0].detach().cpu().numpy().astype(np.float64)


def load_policy(path: Path | str) -> OnnxPolicy | TorchScriptPolicy:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"policy not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".onnx":
        return OnnxPolicy(path)
    if suffix == ".pt":
        return TorchScriptPolicy(path)
    raise ValueError(f"unsupported policy format '{suffix}'; expected .onnx or .pt")
