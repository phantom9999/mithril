"""Export a PyTorch model to both TorchScript (.pt) and AOTInductor (.pt2).

Recommended with PyTorch 2.16+ (compatible with PyTorch 2.6+).

Usage:
    python3 example/export_aoti.py --out-dir data/model_aoti/20261227 --format aoti --device cpu --max-batch 64
    python3 example/export_aoti.py --out-dir data/model_aoti/20261227 --format aoti --device cuda --dtype bf16 --max-autotune
"""

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import Dict

import torch
from torch import nn

from model import Net


class FlatNetWrapper(nn.Module):
    """Wraps Net so torch.export / AOTI uses positional tensor args/outputs."""

    def __init__(self, inner: Net) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.inner({"img": img})["result"]


def _proto_dtype(dtype_name: str) -> str:
    return {
        "fp32": "DT_FLOAT",
        "fp16": "DT_FP16",
        "bf16": "DT_BF16",
    }[dtype_name]


def _torch_dtype(dtype_name: str) -> torch.dtype:
    return {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[dtype_name]


def write_feature_spec(out_dir: Path, input_format: str, dtype_name: str = "fp32") -> None:
    pb_dtype = _proto_dtype(dtype_name)
    spec_text = (
        'feature_specs {\n'
        '  name: "img"\n'
        '  shape: 1\n'
        '  shape: 28\n'
        '  shape: 28\n'
        f'  dtype: {pb_dtype}\n'
        '}\n'
        'output_specs {\n'
        '  name: "result"\n'
        '  shape: 10\n'
        f'  dtype: {pb_dtype}\n'
        '}\n'
        f'input_format: {input_format}\n'
    )
    (out_dir / "feature.txt").write_text(spec_text, encoding="utf-8")


def export_torchscript(model: Net, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    scripted = torch.jit.script(model)
    scripted.save(str(out_dir / "model.pt"))
    write_feature_spec(out_dir, "INPUT_FORMAT_DICT", "fp32")
    (out_dir / "md5.txt").write_text("", encoding="utf-8")
    (out_dir / "_SUCCESS").write_text("", encoding="utf-8")
    print(f"Exported TorchScript model to {out_dir / 'model.pt'}")


def export_aoti(
    model: Net,
    out_dir: Path,
    device: str,
    max_batch: int,
    dtype_name: str = "fp32",
    max_autotune: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_dtype = _torch_dtype(dtype_name)
    wrapper = FlatNetWrapper(model).to(device=device).eval()
    example_input = torch.randn(2, 1, 28, 28, device=device, dtype=t_dtype)

    batch_dim = torch.export.Dim("batch", min=1, max=max_batch)
    inductor_configs = {}
    if max_autotune:
        inductor_configs["max_autotune"] = True

    autocast_ctx = (
        torch.autocast(device_type=device, dtype=t_dtype)
        if dtype_name in ("fp16", "bf16")
        else nullcontext()
    )

    with torch.no_grad(), autocast_ctx:
        exported = torch.export.export(
            wrapper,
            (example_input,),
            dynamic_shapes={"img": {0: batch_dim}},
        )
        # Preserve autocast dtypes inside the exported program graph for PyTorch 2.6+..2.16+.
        if dtype_name in ("fp16", "bf16"):
            exported = exported.run_decompositions()
        package_path = torch._inductor.aoti_compile_and_package(
            exported,
            package_path=str(out_dir / "model.pt2"),
            inductor_configs=inductor_configs or None,
        )

    write_feature_spec(out_dir, "INPUT_FORMAT_TENSOR_LIST", dtype_name)
    (out_dir / "md5.txt").write_text("", encoding="utf-8")
    (out_dir / "_SUCCESS").write_text("", encoding="utf-8")
    print(f"Exported AOTI package ({dtype_name}, max_autotune={max_autotune}) to {package_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Net to TorchScript and AOTInductor (.pt2)")
    parser.add_argument("--checkpoint", type=str, default="", help="Optional state_dict checkpoint path")
    parser.add_argument("--out-dir", type=str, required=True, help="Version output directory")
    parser.add_argument("--format", choices=["torchscript", "aoti", "both"], default="both")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--max-autotune", action="store_true", help="Enable Inductor max_autotune for AOTI")
    args = parser.parse_args()

    cxx11_abi = torch.compiled_with_cxx11_abi() if hasattr(torch, "compiled_with_cxx11_abi") else True
    print(f"Using PyTorch {torch.__version__} (cxx11_abi={cxx11_abi})")

    model = Net().eval()
    if args.checkpoint:
        state_dict: Dict[str, torch.Tensor] = torch.load(
            args.checkpoint, map_location="cpu", weights_only=True
        )
        model.load_state_dict(state_dict)

    base_dir = Path(args.out_dir)
    if args.format == "torchscript":
        export_torchscript(model, base_dir)
    elif args.format == "aoti":
        export_aoti(model, base_dir, args.device, args.max_batch, args.dtype, args.max_autotune)
    else:
        export_torchscript(model, base_dir / "torchscript")
        export_aoti(model, base_dir / "aoti", args.device, args.max_batch, args.dtype, args.max_autotune)


if __name__ == "__main__":
    main()
