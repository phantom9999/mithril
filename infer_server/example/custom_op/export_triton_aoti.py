"""Export a Triton custom kernel into an AOTInductor (.pt2) package.

AOTInductor compiles @triton.jit kernels embedded via @torch.library.triton_op
directly into native cubin/ptx launchers inside the .pt2 archive, so infer_server
runs them in pure C++ (AotiServable) with zero Python runtime dependency and full
CUDA Stream Pool / CUDA Graph compatibility.

Requirements (export-time only):
    PyTorch >= 2.6 (2.16+ recommended), Triton >= 3.x, NVIDIA GPU

Usage:
    python3 example/custom_op/export_triton_aoti.py --out-dir data/triton_demo/20261227 --max-batch 64
"""

import argparse
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _add_relu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, tl.maximum(x + y, 0.0), mask=mask)


@torch.library.triton_op("infer_ops::triton_add_relu", mutates_args={})
def triton_add_relu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    torch.library.wrap_triton(_add_relu_kernel)[grid](x, y, out, n_elements, BLOCK_SIZE=1024)
    return out


class TritonAddReluModule(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return triton_add_relu(x, y)


def write_feature_spec(out_dir: Path, hidden_dim: int) -> None:
    spec_text = (
        f'feature_specs {{\n  name: "x"\n  shape: {hidden_dim}\n  dtype: DT_FLOAT\n}}\n'
        f'feature_specs {{\n  name: "y"\n  shape: {hidden_dim}\n  dtype: DT_FLOAT\n}}\n'
        f'output_specs {{\n  name: "out"\n  shape: {hidden_dim}\n  dtype: DT_FLOAT\n}}\n'
        'input_format: INPUT_FORMAT_TENSOR_LIST\n'
    )
    (out_dir / "feature.txt").write_text(spec_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Triton op into an AOTI .pt2 package")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--max-batch", type=int, default=64)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required to export Triton AOTI kernels.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = TritonAddReluModule().cuda().eval()
    ex_x = torch.randn(2, args.hidden_dim, device="cuda", dtype=torch.float32)
    ex_y = torch.randn(2, args.hidden_dim, device="cuda", dtype=torch.float32)

    batch_dim = torch.export.Dim("batch", min=1, max=args.max_batch)
    with torch.no_grad():
        exported = torch.export.export(
            model,
            (ex_x, ex_y),
            dynamic_shapes={"x": {0: batch_dim}, "y": {0: batch_dim}},
        )
        package_path = torch._inductor.aoti_compile_and_package(
            exported,
            package_path=str(out_dir / "model.pt2"),
        )

    write_feature_spec(out_dir, args.hidden_dim)
    (out_dir / "md5.txt").write_text("", encoding="utf-8")
    (out_dir / "_SUCCESS").write_text("", encoding="utf-8")
    print(f"Exported Triton AOTI package to {package_path}")


if __name__ == "__main__":
    main()
