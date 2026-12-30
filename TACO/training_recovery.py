"""Checkpoint helpers for trusted, locally generated training states."""
import ast
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch


MACHINE_SETTINGS = {"dataset_dir", "output_dir", "device"}


def training_config_signature(config):
    settings = asdict(config)
    for name in MACHINE_SETTINGS:
        settings.pop(name)
    settings["image_extensions"] = sorted(settings["image_extensions"])
    return settings


def normalize_training_signature(signature):
    config = signature["config"]
    if not isinstance(config, str):
        return signature

    # Older checkpoints used the dataclass repr, including native paths and an
    # unordered frozenset. Read its values without evaluating function calls.
    expression = ast.parse(config, mode="eval").body
    settings = {}
    for field in expression.keywords:
        if field.arg in MACHINE_SETTINGS:
            continue
        value = field.value
        if field.arg == "image_extensions":
            extensions = ast.literal_eval(value.args[0]) if value.args else ()
            settings[field.arg] = sorted(extensions)
        else:
            settings[field.arg] = ast.literal_eval(value)
    return {**signature, "config": settings}


def atomic_save(state, path):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None and torch.cuda.is_available():
        available_states = state['cuda'][:torch.cuda.device_count()]
        torch.cuda.set_rng_state_all([value.cpu() for value in available_states])
