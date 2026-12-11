"""LoopInMaze: Compact Core-4 research framework for Looped, Basis-Sharing, and Untied Transformers on 2D Mazes."""

from .config import CORE4_ARCHS, DIFFICULTY_BANDS, ModelConfig, TrainConfig
from .model import (
    BasisMazeTransformer,
    DeepMazeTransformer,
    LoopedMazeTransformer,
    build_model,
    count_parameters,
)

__all__ = [
    "CORE4_ARCHS",
    "DIFFICULTY_BANDS",
    "ModelConfig",
    "TrainConfig",
    "LoopedMazeTransformer",
    "BasisMazeTransformer",
    "DeepMazeTransformer",
    "build_model",
    "count_parameters",
]
