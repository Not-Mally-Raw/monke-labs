import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List

import torch

from autograd import MLP as PyMLP, MSELoss as PyMSELoss, Value as PyValue

FIXED_WEIGHTS = [
    0.15, -0.35, 0.45, 0.25, -0.55, 0.10, -0.20, 0.60,
    0.0,   0.0,  0.0,  0.0,
    -0.40, 0.50, -0.25, 0.35,
    0.0,
]


def run_cpp_verify(cpp_bin: Path) -> dict:
    proc = subprocess.run([str(cpp_bin), "--verify-json"], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def run_py_verify() -> dict:
    x = PyValue(0.75)
    expr = (x * x + PyValue(2.0) * x) * (PyValue(1.5) * x + PyValue(-0.25)).tanh() + (
        x.exp() + PyValue(1.0)
    ).log() / (x + PyValue(1.2))
    expr.backward()

    mlp = PyMLP(2, [4, 1], seed=42)
    params = mlp.parameters()
    assert len(params) == len(FIXED_WEIGHTS)
    for p, w in zip(params, FIXED_WEIGHTS):
        p.data = w
        p.grad = 0.0

    loss = PyMSELoss()(mlp([PyValue(0.5), PyValue(-0.25)]), [PyValue(1.0)])
    loss.backward()

    return {
        "expr_out": expr.data,
        "expr_dx": x.grad,
        "mlp_loss": loss.data,
        "mlp_grads": [p.grad for p in params],
    }


def run_torch_verify() -> dict:
    x = torch.tensor(0.75, dtype=torch.float64, requires_grad=True)
    expr = (x * x + 2.0 * x) * torch.tanh(1.5 * x - 0.25) + torch.log(torch.exp(x) + 1.0) / (x + 1.2)
    expr.backward()

    w1 = torch.tensor(FIXED_WEIGHTS[0:8], dtype=torch.float64).reshape(4, 2).requires_grad_(True)
    b1 = torch.tensor(FIXED_WEIGHTS[8:12], dtype=torch.float64).requires_grad_(True)
    w2 = torch.tensor(FIXED_WEIGHTS[12:16], dtype=torch.float64).reshape(1, 4).requires_grad_(True)
    b2 = torch.tensor(FIXED_WEIGHTS[16:17], dtype=torch.float64).requires_grad_(True)

    inp = torch.tensor([0.5, -0.25], dtype=torch.float64)
    tgt = torch.tensor([1.0], dtype=torch.float64)
    h = torch.tanh(inp @ w1.t() + b1)
    pred = h @ w2.t() + b2
    loss = torch.mean((pred - tgt) ** 2)
    loss.backward()

    torch_grads = (
        w1.grad.flatten().tolist()
        + b1.grad.flatten().tolist()
        + w2.grad.flatten().tolist()
        + b2.grad.flatten().tolist()
    )

    return {
        "expr_out": float(expr.item()),
        "expr_dx": float(x.grad.item()),
        "mlp_loss": float(loss.item()),
        "mlp_grads": [float(g) for g in torch_grads],
    }


def max_abs_diff(a: List[float], b: List[float]) -> float:
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def main() -> int:
    here = Path(__file__).resolve().parent
    t0 = time.perf_counter()

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
        cpp_bin = Path(tmp.name)

    try:
        subprocess.run(
            ["clang++", "-std=c++20", "-O3", "-march=native", "-Wall", "-Wextra", f"-I{here}", str(here / "main.cpp"), "-o", str(cpp_bin)],
            check=True,
        )
        cpp_res = run_cpp_verify(cpp_bin)
    finally:
        cpp_bin.unlink(missing_ok=True)

    py_res = run_py_verify()
    th_res = run_torch_verify()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    diff_expr_out_cpp_py = abs(cpp_res["expr_out"] - py_res["expr_out"])
    diff_expr_out_cpp_th = abs(cpp_res["expr_out"] - th_res["expr_out"])
    diff_expr_dx_cpp_py = abs(cpp_res["expr_dx"] - py_res["expr_dx"])
    diff_expr_dx_cpp_th = abs(cpp_res["expr_dx"] - th_res["expr_dx"])
    diff_mlp_grad_cpp_py = max_abs_diff(cpp_res["mlp_grads"], py_res["mlp_grads"])
    diff_mlp_grad_cpp_th = max_abs_diff(cpp_res["mlp_grads"], th_res["mlp_grads"])

    tol = 1e-6
    print(f"verify elapsed_ms          : {elapsed_ms:.2f}")
    print(f"expr_out diff (C++ vs Py)  : {diff_expr_out_cpp_py:.3e}")
    print(f"expr_out diff (C++ vs Th)  : {diff_expr_out_cpp_th:.3e}")
    print(f"expr_dx  diff (C++ vs Py)  : {diff_expr_dx_cpp_py:.3e}")
    print(f"expr_dx  diff (C++ vs Th)  : {diff_expr_dx_cpp_th:.3e}")
    print(f"mlp_grad diff (C++ vs Py)  : {diff_mlp_grad_cpp_py:.3e}")
    print(f"mlp_grad diff (C++ vs Th)  : {diff_mlp_grad_cpp_th:.3e}")
    print(f"mlp_loss (C++ / Py / Th)   : {cpp_res['mlp_loss']:.8f} / {py_res['mlp_loss']:.8f} / {th_res['mlp_loss']:.8f}")

    assert diff_expr_out_cpp_py < tol
    assert diff_expr_out_cpp_th < tol
    assert diff_expr_dx_cpp_py < tol
    assert diff_expr_dx_cpp_th < tol
    assert diff_mlp_grad_cpp_py < tol
    assert diff_mlp_grad_cpp_th < tol
    print("PASS: All Gate 1 parity checks < 1e-6")
    return 0


if __name__ == "__main__":
    sys.exit(main())