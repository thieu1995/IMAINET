"""Immune algorithm-inspired neural networks."""

from .features import DataTransformer, SoniaTransformer
from .gradient import SoniaClassifier, SoniaRegressor
from .hybrid import HybridSoniaClassifier, HybridSoniaRegressor
from .pruning import PrunedSoniaClassifier, PrunedSoniaRegressor
from .ridge import RidgeSoniaClassifier, RidgeSoniaRegressor
from .search import MhaSoniaClassifier, MhaSoniaRegressor
from .ssnn import ImmuneSsnnTransformer, SomSsnnTransformer
from .structure import StructureSsnnRegressor, StructureSsnnClassifier

__version__ = "1.0.0"
__all__ = [
    "DataTransformer",
    "HybridSoniaClassifier",
    "HybridSoniaRegressor",
    "ImmuneSsnnTransformer",
    "MhaSoniaClassifier",
    "MhaSoniaRegressor",
    "PrunedSoniaClassifier",
    "PrunedSoniaRegressor",
    "RidgeSoniaClassifier",
    "RidgeSoniaRegressor",
    "SomSsnnTransformer",
    "SoniaClassifier",
    "SoniaRegressor",
    "SoniaTransformer",
    "StructureSsnnClassifier",
    "StructureSsnnRegressor",
]
