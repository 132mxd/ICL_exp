"""ICL 演示样本选择器；每种选择方法在独立模块中实现。"""

from .random_selector import select_random_examples
from .bm25_selector import BM25Selector
from .kate_selector import DEFAULT_KATE_ENCODER, KATESelector, TransformerMeanEncoder
from .ceil_selector import CEILEncoder, CEILSelector, greedy_dpp_map
from .case_selector import CASESelector, load_case_selection
from .genicl_selector import (
    DEFAULT_GENICL_E5_MODEL,
    GenICLE5Encoder,
    GenICLScorer,
    GenICLSelector,
    latent_description,
)

__all__ = [
    "select_random_examples",
    "BM25Selector",
    "DEFAULT_KATE_ENCODER",
    "KATESelector",
    "TransformerMeanEncoder",
    "CEILEncoder",
    "CEILSelector",
    "CASESelector",
    "load_case_selection",
    "DEFAULT_GENICL_E5_MODEL",
    "GenICLE5Encoder",
    "GenICLScorer",
    "GenICLSelector",
    "latent_description",
    "greedy_dpp_map",
]
