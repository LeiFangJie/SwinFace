
def build_model(cfg):
    """构建模型

    network 为边缘端主干（mobilenetv2 / edge_resnet34）时返回边缘端 4 任务模型；
    其余情况保持原 SwinFace（backbone + FAM + TSS + OM）路径。
    """
    if getattr(cfg, "network", None) in ("mobilenetv2", "edge_resnet34"):
        from edge.model import build_edge_model
        return build_edge_model(cfg)

    # 原 SwinFace 分支延迟导入，避免未安装 timm 时影响边缘端路径
    from backbones import get_model
    from analysis import subnets

    backbone = get_model(cfg.network, num_features=cfg.embedding_size)

    fam = subnets.FeatureAttentionModule(
        in_chans=cfg.fam_in_chans, kernel_size=cfg.fam_kernel_size,
        conv_shared=cfg.fam_conv_shared, conv_mode=cfg.fam_conv_mode,
        channel_attention=cfg.fam_channel_attention, spatial_attention=cfg.fam_spatial_attention,
        pooling=cfg.fam_pooling, la_num_list=cfg.fam_la_num_list)
    tss = subnets.TaskSpecificSubnets()
    om = subnets.OutputModule()

    model = subnets.ModelBox(backbone=backbone, fam=fam, tss=tss, om=om, feature=cfg.fam_feature)

    return model
