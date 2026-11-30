"""
Dataset module for CAT-SAR framework.
Provides online dataset loading, preprocessing, and batch collation.
"""

from .data_loader import load_online_dataset, MovieLensOnlineLoader, AmazonBeautyOnlineLoader
from .preprocess import RecommendationDataset, build_dataloaders

__all__ = [
    "load_online_dataset",
    "MovieLensOnlineLoader",
    "AmazonBeautyOnlineLoader",
    "RecommendationDataset",
    "build_dataloaders",
]
