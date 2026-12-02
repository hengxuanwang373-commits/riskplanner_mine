from hydra.utils import instantiate
from omegaconf import OmegaConf


def load_meanfuser_config(path):
    """Load either an agent YAML or a saved training Hydra config."""
    yaml = OmegaConf.load(path)
    config = OmegaConf.to_container(yaml.get("agent", yaml).config, resolve=True)
    legacy_scales = config.pop("use_od_keypoint_laplace", None)
    if legacy_scales is not None:
        config.setdefault("use_od_center_laplace", legacy_scales)
    for key in ("od_keypoint_min_scale", "od_corner_nll_weight", "road_boundary_min_scale"):
        config.pop(key, None)
    return instantiate(config)
