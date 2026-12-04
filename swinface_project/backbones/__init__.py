

def get_model(name, **kwargs):

    if name == "swin_t":
        num_features = kwargs.get("num_features", 512)
        from .swin import SwinTransformer
        return SwinTransformer(num_classes=num_features)

    elif name == "mobilenetv2":
        from .mobilenetv2 import MobileNetV2Backbone
        return MobileNetV2Backbone(
            num_features=kwargs.get("num_features", 512),
            width_mult=kwargs.get("width_mult", 1.0),
            pretrained=kwargs.get("pretrained", True),
        )

    else:
        raise ValueError(f"未知的主干网络: {name}")
