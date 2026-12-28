"""Immune algorithm-inspired neural networks."""

from .features import DataTransformer, SoniaTransformer

__version__ = "1.0.0"
__all__ = ["DataTransformer", "SoniaTransformer"]

from .gradient import SoniaClassifier, SoniaRegressor

__all__ += ["SoniaClassifier", "SoniaRegressor"]

from .ridge import RidgeSoniaClassifier, RidgeSoniaRegressor

__all__ += ["RidgeSoniaClassifier", "RidgeSoniaRegressor"]

from .search import MhaSoniaClassifier, MhaSoniaRegressor

__all__ += ["MhaSoniaClassifier", "MhaSoniaRegressor"]

from .hybrid import HybridSoniaClassifier, HybridSoniaRegressor

__all__ += ["HybridSoniaClassifier", "HybridSoniaRegressor"]

from .ssnn import ImmuneSsnnTransformer, SomSsnnTransformer

__all__ += ["ImmuneSsnnTransformer", "SomSsnnTransformer"]

from .pruning import PrunedSoniaClassifier, PrunedSoniaRegressor

__all__ += ["PrunedSoniaClassifier", "PrunedSoniaRegressor"]

from .structure import StructureSsnnRegressor, StructureSsnnClassifier

__all__ += ["StructureSsnnRegressor", "StructureSsnnClassifier"]
