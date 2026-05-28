from __future__ import annotations

from typing import Any


def patch_importlib_metadata() -> None:
    import importlib.metadata

    if hasattr(importlib.metadata, "packages_distributions"):
        return

    try:
        import importlib_metadata
    except ImportError:
        return

    importlib.metadata.packages_distributions = importlib_metadata.packages_distributions  # type: ignore[attr-defined]


def patch_funasr_checkpoint_loader() -> None:
    """Avoid a Windows torch storage crash in FunASR's checkpoint loader.

    FunASR 1.3.5 deep-copies the whole checkpoint before loading weights. On some
    Windows CUDA setups that can crash inside torch.storage.clone. The copy is
    not needed for inference, so this patch keeps the upstream mapping behavior
    while reading tensors directly from the loaded checkpoint.
    """

    import logging
    from io import BytesIO

    import torch

    patch_importlib_metadata()

    try:
        import funasr.auto.auto_model as auto_model_module
        import funasr.train_utils.load_pretrained_model as loader_module
    except ImportError:
        return

    if getattr(loader_module.load_pretrained_model, "_safe_no_deepcopy", False):
        auto_model_module.load_pretrained_model = loader_module.load_pretrained_model
        return

    def safe_load_pretrained_model(
        path: str,
        model: torch.nn.Module,
        ignore_init_mismatch: bool = True,
        map_location: str = "cpu",
        oss_bucket: Any | None = None,
        scope_map: Any = None,
        excludes: Any = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        dst_state = model.state_dict()

        logging.info("ckpt: %s", path)
        if oss_bucket is None:
            ori_state = torch.load(path, map_location=map_location)
        else:
            buffer = BytesIO(oss_bucket.get_object(path).read())
            ori_state = torch.load(buffer, map_location=map_location)

        src_state = ori_state
        src_state = src_state["state_dict"] if "state_dict" in src_state else src_state
        src_state = src_state["model_state_dict"] if "model_state_dict" in src_state else src_state
        src_state = src_state["model"] if "model" in src_state else src_state

        local_scope_map = [] if scope_map is None else scope_map
        if isinstance(local_scope_map, str):
            local_scope_map = local_scope_map.split(",")
        else:
            local_scope_map = list(local_scope_map)
        local_scope_map += ["module.", "None"]
        logging.info("scope_map: %s", local_scope_map)

        local_excludes = excludes
        if local_excludes is not None and isinstance(local_excludes, str):
            local_excludes = local_excludes.split(",")
        logging.info("excludes: %s", local_excludes)

        for key in dst_state.keys():
            if local_excludes is not None and any(key.startswith(item) for item in local_excludes):
                logging.info("key: %s excluded", key)
                continue

            src_key = key
            if local_scope_map is not None:
                for index in range(0, len(local_scope_map), 2):
                    src_prefix = local_scope_map[index] if local_scope_map[index].lower() != "none" else ""
                    dst_prefix = (
                        local_scope_map[index + 1]
                        if local_scope_map[index + 1].lower() != "none"
                        else ""
                    )

                    if dst_prefix == "" and (src_prefix + key) in src_state.keys():
                        src_key = src_prefix + key
                    elif key.startswith(dst_prefix) and key.replace(dst_prefix, src_prefix, 1) in src_state.keys():
                        src_key = key.replace(dst_prefix, src_prefix, 1)

            if src_key in src_state.keys():
                if ignore_init_mismatch and dst_state[key].shape != src_state[src_key].shape:
                    logging.info(
                        "ignore_init_mismatch:%s, dst:%s, src:%s",
                        ignore_init_mismatch,
                        (key, dst_state[key].shape),
                        (src_key, src_state[src_key].shape),
                    )
                else:
                    dst_state[key] = src_state[src_key]
            else:
                print(f"Warning, miss key in ckpt: {key}, {path}")

        status = model.load_state_dict(dst_state, strict=True)
        logging.info("Loading ckpt: %s, status: %s", path, status)

    safe_load_pretrained_model._safe_no_deepcopy = True  # type: ignore[attr-defined]
    loader_module.load_pretrained_model = safe_load_pretrained_model
    auto_model_module.load_pretrained_model = safe_load_pretrained_model
