import timm
from huggingface_hub import hf_hub_download
import torch
import torch.nn as nn

from config import CLASSES, USE_PRETRAINED_MODEL, MODEL_SPECS, hf_login


def build_model(model_name, number_of_classes=39, pretrained=None):
    n_classes = number_of_classes or CLASSES
    pretrained = USE_PRETRAINED_MODEL if pretrained is None else False
    model_specs = MODEL_SPECS[model_name]

    if model_name != "retfound":
        return timm.create_model(model_specs["timm_name"], pretrained=pretrained, num_classes=n_classes
                                 , drop_rate=0.3, drop_path_rate=model_specs["drop_path"])
    model = timm.create_model(model_specs["timm_name"], pretrained=False, num_classes=n_classes, global_pool="avg",
                              img_size=224, drop_rate=0.3, drop_path_rate=model_specs["drop_path"])
    if pretrained:
        hf_login()
        path = hf_hub_download("YukunZhou/RETFound_mae_natureCFP", "RETFound_mae_natureCFP.pth")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)[model]
        model_state_dict = model.state_dict()
        ckpt = {k: v for k, v in ckpt.items() if k in model_state_dict and v.shape == model_state_dict[k].shape}
        missing = model.load_state_dict(ckpt, strict=False).missing_keys
        assert set(missing) <= {"head.weight","head.bias","fc_norm.weight","fc_norm.bias"}, missing
    nn.init.trunc_normal_(model.head.weight, std=2e-5)
    return model

def compute_accuracy(y, p):
    pass

def quick_check():
    for name in MODEL_SPECS:
        m = build_model(name, pretrained=True)
        print(f"{name:14s} {sum(p.numel() for p in m.parameters())/1e6:6.1f} M Parameters")
        del m