"""Export a PyTorch model to both TorchScript (.pt) and AOTInductor (.pt2).

Usage:
    python3 example/export_aoti.py --out-dir data/model_aoti/20260101
"""

import argparse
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


def write_feature_spec(out_dir: Path, input_format: str) -> None:
    spec_text = (
        'feature_specs {\n'
        '  name: "img"\n'
        '  shape: 1\n'
        '  shape: 28\n'
        '  shape: 28\n'
        '  dtype: DT_FLOAT\n'
        '}\n'
        'output_specs {\n'
        '  name: "result"\n'
        '  shape: 10\n'
        '  dtype: DT_FLOAT\n'
        '}\n'
        f'input_format: {input_format}\n'
    )
    (out_dir / "feature.txt").write_text(spec_text, encoding="utf-8")


def export_torchscript(model: Net, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    scripted = torch.jit.script(model)
    scripted.save(str(out_dir / "model.pt"))
    write_feature_spec(out_dir, "INPUT_FORMAT_DICT")
    (out_dir / "md5.txt").write_text("", encoding="utf-8")
    (out_dir / "_SUCCESS").write_text("", encoding="utf-8")
    print(f"Exported TorchScript model to {out_dir / 'model.pt'}")


def export_aoti(model: Net, out_dir: Path, device: str, max_batch: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper = FlatNetWrapper(model).to(device).eval()
    example_input = torch.randn(2, 1, 28, 28, device=device, dtype=torch.float32)

    batch_dim = torch.export.Dim("batch", min=1, max=max_batch)
    with torch.no_grad():
        exported = torch.export.export(
            wrapper,
            (example_input,),
            dynamic_shapes={"img": {0: batch_dim}},
        )
        package_path = torch._inductor.aoti_compile_and_package(
            exported,
            package_path=str(out_dir / "model.pt2"),
        )
    write_feature_spec(out_dir, "INPUT_FORMAT_TENSOR_LIST")
    (out_dir / "md5.txt").write_text("", encoding="utf-8")
    (out_dir / "_SUCCESS").write_text("", encoding="utf-8")
    print(f"Exported AOTI package to {package_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Net to TorchScript and AOTInductor (.pt2)")
    parser.add_argument("--checkpoint", type=str, default="", help="Optional state_dict checkpoint path")
    parser.add_argument("--out-dir", type=str, required=True, help="Version output directory")
    parser.add_argument("--format", choices=["torchscript", "aoti", "both"], default="both")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-batch", type=int, default=64)
    args = parser.parse_args()

    model = Net().eval()
    if args.checkpoint:
        state_dict: Dict[str, torch.Tensor] = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state_dict)

    base_dir = Path(args.out_dir)
    if args.format == "torchscript":
        export_torchscript(model, base_dir)
    elif args.format == "aoti":
        export_aoti(model, base_dir, args.device, args.max_batch)
    else:
        export_torchscript(model, base_dir / "torchscript")
        export_aoti(model, base_dir / "aoti", args.device, args.max_batch)


if __name__ == "__main__":
    main()
