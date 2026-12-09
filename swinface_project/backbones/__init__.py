

def get_model(name, **kwargs):

    if name == "swin_t":
        num_features = kwargs.get("num_features", 512)
        from .swin import SwinTransformer
        return SwinTransformer(num_classes=num_features)

    elif name == "mobilenetv2":
        from edge.backbones import MobileNetV2Backbone
        return MobileNetV2Backbone(
            num_features=kwargs.get("num_features", 512),
            pretrained=kwargs.get("pretrained", True),
        )

    elif name == "edge_resnet34":
        from edge.backbones import EdgeResNet34Backbone
        return EdgeResNet34Backbone(
            num_features=kwargs.get("num_features", 512),
            pretrained=kwargs.get("pretrained", True),
        )

    else:
        raise ValueError(f"未知的主干网络: {name}")
