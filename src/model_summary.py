"""Shape test and parameter count of every model.

    python -m src.model_summary

The test uses the 512 pixel training crop and the full 800 pixel image.
Pretrained weights are not needed here, so nothing is downloaded.
"""
import pandas as pd
import torch

from src.config import H, MODEL_NAMES
from src.models import build_model, model_forward
from src.utils import free_gpu_memory


def main():
    rows = []
    for name in MODEL_NAMES:
        model = build_model(name, pretrained=None).eval()
        parameter_count = sum(p.numel() for p in model.parameters())
        with torch.no_grad():
            for width in [512, 800]:
                output = model_forward(model, torch.randn(1, 3, H, width))
                assert output.shape == (1, 4, H, width)
        print(name, "| shape test passed for widths 512 and 800")
        rows.append({"model": name, "parameters (M)": parameter_count / 1e6,
                     "pretrained encoder": name != "scratch_unet"})
        del model
        free_gpu_memory()
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
