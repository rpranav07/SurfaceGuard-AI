"""U-Net with an EfficientNet-B3 encoder (new in V7). Smaller than B4, so it trains faster."""
import segmentation_models_pytorch as smp


def build_unet_effb3(pretrained="imagenet"):
    return smp.Unet(
        encoder_name="efficientnet-b3", encoder_weights=pretrained,
        in_channels=3, classes=4, activation=None
    )
