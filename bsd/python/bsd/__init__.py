"""BSD: Universal two-sector approximate Schur-complement conditioning for QEC decoders."""

from . import _bsd
from ._bsd import (
    BeliefMatchingEngine,
    BetheJointScorer,
    CavityEngine,
    ErasureEngine,
    ReciprocalEngine,
    recompute_priors,
)
from .backends import (
    DecodeResult,
    Status,
    BSDBPOSD,
    BSDChromobius,
    BSDMWPM,
    BSDRelayBP,
    BSDTesseract,
    make_decoder,
)
from .conditioner import ConditionedShot, BSDConditioner
from .dem import (
    Factors,
    SectorGraph,
    build_sector_graph,
    circuit_dem,
    classify_css_components,
    classify_css_sectors,
    complement_high_probs,
    dem_to_canonical_matrices,
    filter_dem_observables,
    matrices_to_dem,
    preprocess_dem_factors,
)
from .erasure import BSDErasureMWPM, ErasureChannel, BSDErasureConditioner, extract_erasure_channel
from .reciprocal import BSD2PDecoder, ReciprocalDecoder

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "_bsd",
    "CavityEngine",
    "ReciprocalEngine",
    "BeliefMatchingEngine",
    "BetheJointScorer",
    "ErasureEngine",
    "recompute_priors",
    "Status",
    "DecodeResult",
    "Factors",
    "SectorGraph",
    "ConditionedShot",
    "BSDConditioner",
    "BSDErasureMWPM",
    "ErasureChannel",
    "BSDErasureConditioner",
    "BSD2PDecoder",
    "ReciprocalDecoder",
    "extract_erasure_channel",
    "BSDMWPM",
    "BSDChromobius",
    "BSDBPOSD",
    "BSDTesseract",
    "BSDRelayBP",
    "make_decoder",
    "circuit_dem",
    "dem_to_canonical_matrices",
    "preprocess_dem_factors",
    "classify_css_components",
    "classify_css_sectors",
    "filter_dem_observables",
    "build_sector_graph",
    "complement_high_probs",
    "matrices_to_dem",
]
