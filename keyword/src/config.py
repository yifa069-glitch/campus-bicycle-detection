"""加载相对于项目目录的推理配置。"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data"

class ConfigError(RuntimeError):
    """配置错误。"""


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_merge(dict(out[key]), value)
        else:
            out[key] = copy.deepcopy(value)
    return out


@dataclass
class Config:
    """轻量配置对象，支持点分路径访问。"""

    raw: dict[str, Any]
    project_root: Path = PROJECT_ROOT
    config_path: Path = DEFAULT_CONFIG_PATH

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(cur, Mapping) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        cur = self.raw
        for part in parts[:-1]:
            nxt = cur.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[part] = nxt
            cur = nxt
        cur[parts[-1]] = value

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.raw)

    @property
    def outputs_dir(self) -> Path:
        p = Path(self.get("project.outputs_dir", "outputs"))
        return p if p.is_absolute() else (self.project_root / p)

    @property
    def cache_dir(self) -> Path:
        p = Path(self.get("project.cache_dir", "outputs/cache"))
        return p if p.is_absolute() else (self.project_root / p)

    @property
    def dataset_root(self) -> Path:
        return Path(str(self.get("data.dataset_root", DEFAULT_DATASET_ROOT))).expanduser()

    def resolve_project_path(self, value: str | os.PathLike[str]) -> Path:
        p = Path(value)
        return p if p.is_absolute() else (self.project_root / p)


def load_config(
    config_path: str | os.PathLike[str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise ConfigError(f"配置文件不存在：{path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件根节点必须是 mapping：{path}")
    if overrides:
        data = _deep_merge(data, overrides)
    cfg = Config(raw=data, config_path=path)
    _check_outputs_location(cfg)
    return cfg


def _check_outputs_location(cfg: Config) -> None:
    """确保产物目录不在数据集目录内。"""
    outputs = cfg.outputs_dir.resolve()
    dataset = cfg.dataset_root.resolve(strict=False)
    try:
        outputs.relative_to(dataset)
    except ValueError:
        return
    raise ConfigError(
        "outputs_dir 不能位于数据集目录内；请把训练产物写到项目 outputs/ 下。\n"
        f"outputs={outputs}\n dataset={dataset}"
    )
