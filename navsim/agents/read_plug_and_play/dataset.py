"""Join the frozen perception cache and READ sidecars without sensor reads."""

from collections import OrderedDict
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from .aux_cache import MAP_KEYS, frozen_manifest, manifest_identity, read_shard, source_groups
from .config import AUX, FRAMES, FROZEN_CACHE, GRID, LOGS, STEPS

FEATURES = ("bev_feature", "ego_status", "od_boxes", "od_exist_logits", "od_center_scale",
            "static_prior", "vru_prior")
TARGETS = ("gt_trajectory", "gt_trajectory_mask")


class READCacheDataset(Dataset):
    def __init__(self, split, *, supervision=True):
        self.split = split
        self.manifest = frozen_manifest(split)
        self.groups = source_groups(self.manifest)
        self.identity = manifest_identity(split)
        self.map_root = AUX / "map_preds" / split
        self.mask_root = AUX / "supervision_masks" / split
        map_manifest = self._manifest(self.map_root)
        if map_manifest["shards"] != list(self.groups):
            raise ValueError(f"Map manifest shard order differs from the frozen cache for {split}")
        self.masks = None
        if supervision:
            supervision_manifest = self._manifest(self.mask_root)
            self.masks = supervision_manifest["index"]
            if self.masks.keys() != set(self.manifest["tokens"]) or supervision_manifest["logs"] != LOGS[split]:
                raise ValueError(f"Supervision manifest has missing or unexpected tokens for {split}")
        self._features = OrderedDict()
        self._masks = OrderedDict()

    def _manifest(self, root):
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["frames"] != FRAMES[self.split] or any(manifest[key] != value for key, value in self.identity.items()):
            raise ValueError(f"Stale or incomplete READ sidecar {root}")
        return manifest

    @staticmethod
    def _cached(cache, key, load, *, limit):
        if key not in cache:
            cache[key] = load()
            if len(cache) > limit:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return cache[key]

    def _feature_shard(self, name):
        def load():
            frozen = read_shard(FROZEN_CACHE / self.split / name)
            pred = read_shard(self.map_root / name)
            tokens = self.groups[name]
            if frozen["token"] != tokens or pred["tokens"] != tokens or pred["identity"] != self.identity:
                raise ValueError(f"Misaligned READ map source shard {name}")
            keys = FEATURES + (TARGETS if self.masks is not None else ())
            return {**{key: frozen[key] for key in keys}, **{key: pred[key] for key in MAP_KEYS}}

        return self._cached(self._features, name, load, limit=4)

    def _mask_shard(self, name):
        def load():
            shard = read_shard(self.mask_root / name)
            if shard["identity"] != self.identity:
                raise ValueError(f"Stale supervision shard {name}")
            return shard

        return self._cached(self._masks, name, load, limit=24)

    def __len__(self):
        return len(self.manifest["tokens"])

    def __getitem__(self, index):
        token = self.manifest["tokens"][index]
        name, offset = self.manifest["index"][index]
        result = {key: tensor[offset] for key, tensor in self._feature_shard(name).items()}
        result["token"] = token
        if self.masks is not None:
            mask_name, row = self.masks[token]
            shard = self._mask_shard(mask_name)
            if shard["tokens"][row] != token:
                raise ValueError(f"Misaligned READ supervision for {token}")
            static = np.unpackbits(shard["static_packed"][row].numpy()).reshape(GRID, GRID)
            dynamic = np.unpackbits(shard["dynamic_packed"][row].numpy()).reshape(STEPS, GRID, GRID)
            result["static_mask"] = torch.from_numpy(static.astype(bool))
            result["dynamic_mask"] = torch.from_numpy(dynamic.astype(bool))
        return result

    def epoch_order(self, seed):
        """Shuffle shard order and rows within shards while retaining mmap locality."""
        rng = np.random.default_rng(seed)
        offsets = np.cumsum([0, *(len(tokens) for tokens in self.groups.values())])
        return np.concatenate([rng.permutation(np.arange(offsets[i], offsets[i + 1]))
                               for i in rng.permutation(len(self.groups))])


def load_residual_scales():
    manifest = json.loads((AUX / "cv_residual_p90_scales.json").read_text())
    if any(manifest[key] != value for key, value in manifest_identity("train").items()):
        raise ValueError("CV scales do not match the frozen train cache")
    scales = torch.tensor(manifest["scales_m"], dtype=torch.float32)
    if (manifest["frames"] != FRAMES["train"] or manifest["logs"] != LOGS["train"]
            or scales.shape != (STEPS,) or not torch.isfinite(scales).all() or torch.any(scales <= 0)):
        raise ValueError("Invalid residual scales or training split coverage")
    return scales
