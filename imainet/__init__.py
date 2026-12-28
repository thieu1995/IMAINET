"""Immune algorithm-inspired neural networks."""

from .dynamic import DynamicSsnnClassifier, DynamicSsnnRegressor
from .features import DataTransformer, SoniaTransformer
from .feedback import FeedbackSsnnRegressor
from .fuzzy import FuzzySoniaTransformer
from .gradient import SoniaClassifier, SoniaRegressor
from .hybrid import HybridSoniaClassifier, HybridSoniaRegressor
from .pareto import ParetoSsnnClassifier, ParetoSsnnRegressor
from .pruning import PrunedSoniaClassifier, PrunedSoniaRegressor
from .ridge import RidgeSoniaClassifier, RidgeSoniaRegressor
from .search import MhaSoniaClassifier, MhaSoniaRegressor
from .ssnn import ImmuneSsnnTransformer, SomSsnnTransformer, GridSoniaTransformer
from .structure import StructureSsnnRegressor, StructureSsnnClassifier

__version__ = "1.0.0"
__all__ = [
    "DataTransformer",
    "DynamicSsnnClassifier",
    "DynamicSsnnRegressor",
    "FeedbackSsnnRegressor",
    "FuzzySoniaTransformer",
    "GridSoniaTransformer",
    "HybridSoniaClassifier",
    "HybridSoniaRegressor",
    "ImmuneSsnnTransformer",
    "MhaSoniaClassifier",
    "MhaSoniaRegressor",
    "ParetoSsnnClassifier",
    "ParetoSsnnRegressor",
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
