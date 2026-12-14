"""关键词多标签分类器：MLP 滑窗 / Bi-GRU + attention pooling。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn


class KeywordMLP(nn.Module):
    """窗口特征 (B, W*D) -> 多标签 logits。

    why：窗口是局部动作，MLP 先把高维窗口压到 512/256，避免小数据直接
    在 3300 维上过拟合；两个 dropout 都是 0.3。
    """

    def __init__(self, input_dim: int, num_classes: int, hidden1: int = 512, hidden2: int = 256, dropout: float = 0.3):
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden2, num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """返回 256 维段/窗口表示，供检索回退使用。"""
        return self.net(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


class KeywordBiGRU(nn.Module):
    """(B,T,D) -> Bi-GRU -> attention pooling -> logits。

    why attention：不是所有帧都同样重要；让模型自己给“关键词动作帧”更高权重，
    比简单平均更能保留局部动作，同时 mask 掉缺失手帧。
    """

    def __init__(self, input_dim: int, num_classes: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden = int(hidden)
        self.gru = nn.GRU(
            input_dim,
            hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.attn = nn.Linear(hidden * 2, 1)
        self.head = nn.Linear(hidden * 2, num_classes)

    def embed(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        h, _ = self.gru(x)
        if valid is None:
            mask = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        else:
            mask = valid.to(device=h.device, dtype=torch.bool)
        # padding / invalid 帧不参与 attention；why：缺失手帧的坐标是手腕复制，
        # 如果参与池化会把 42 个重复点当成真实动作。
        score = self.attn(h).squeeze(-1).masked_fill(~mask, -1e9)
        alpha = torch.softmax(score, dim=1)
        return (h * alpha.unsqueeze(-1)).sum(dim=1)

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.dropout(self.embed(x, valid)))


def build_model(
    *,
    model_type: str,
    input_dim: int,
    num_classes: int,
    window: int = 11,
    dropout: float = 0.3,
    hidden: int = 128,
) -> nn.Module:
    """按配置创建模型；why：训练/推理共享同一构造，避免窗口维度错位。"""
    if model_type == "mlp":
        return KeywordMLP(input_dim * window, num_classes, dropout=dropout)
    if model_type == "gru":
        return KeywordBiGRU(input_dim, num_classes, hidden=hidden, dropout=dropout)
    raise ValueError(f"未知 model_type={model_type!r}（mlp/gru）")


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    model_type: str,
    layout: str,
    input_dim: int,
    num_classes: int,
    class_tokens: list[str],
    split_name: str,
    seed: int,
    feature_config: Mapping[str, Any],
    train_ids: list[str],
    extra: Mapping[str, Any] | None = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "model_type": model_type,
        "layout": layout,
        "input_dim": int(input_dim),
        "num_classes": int(num_classes),
        "class_tokens": list(class_tokens),
        "split_name": split_name,
        "seed": int(seed),
        "feature_config": dict(feature_config),
        "train_ids": list(train_ids),
        "note": "keyword_multilabel; not a sentence generator",
    }
    if extra:
        payload.update(dict(extra))
    torch.save(payload, p)
    return p


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    p = Path(path)
    ckpt = torch.load(p, map_location=device, weights_only=True)
    model = build_model(
        model_type=str(ckpt["model_type"]),
        input_dim=int(ckpt["input_dim"]),
        num_classes=int(ckpt["num_classes"]),
        window=int(ckpt.get("feature_config", {}).get("window", 11)),
        dropout=float(ckpt.get("feature_config", {}).get("dropout", 0.3)),
        hidden=int(ckpt.get("feature_config", {}).get("hidden", 128)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt
