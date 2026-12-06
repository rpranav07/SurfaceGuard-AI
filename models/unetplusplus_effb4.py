"""U-Net++ with an EfficientNet-B4 encoder (from V6, the best V6 model)."""
import segmentation_models_pytorch as smp


def build_unetplusplus_effb4(pretrained="imagenet"):
    return smp.UnetPlusPlus(
        encoder_name="efficientnet-b4", encoder_weights=pretrained,
        in_channels=3, classes=4, activation=None
    )
