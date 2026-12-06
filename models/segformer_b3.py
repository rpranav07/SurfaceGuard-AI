"""SegFormer with a MiT-B3 encoder (from V6)."""
import segmentation_models_pytorch as smp


def build_segformer_b3(pretrained="imagenet"):
    # SegFormer gives a smaller output, upsampling=4 brings it closer to the input size.
    # model_forward() in models/__init__.py resizes the rest.
    return smp.Segformer(
        encoder_name="mit_b3", encoder_weights=pretrained,
        in_channels=3, classes=4, activation=None, upsampling=4
    )
