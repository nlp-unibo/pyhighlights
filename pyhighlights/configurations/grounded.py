"""Grounded SPP: the comparer, and a model that reads a knowledge base."""

from typing import TYPE_CHECKING, List

from cinnamon.configuration import Configuration, Param
from cinnamon.registry import RegistrationKey, register_class

from pyhighlights.configurations.base import SPPModelConfig
from pyhighlights.configurations.keys import (
    CLASSIFICATION_LOSS,
    ENTAILMENT_COMPARER,
    GRU_GROUNDED,
    KNOWLEDGE_LOSS,
    KNOWLEDGE_SPARSITY_LOSS,
    PAIR_CONTIGUITY_LOSS,
    PAIR_SPARSITY_LOSS,
    TRANSFORMER_BACKBONE,
    TRANSFORMER_GROUNDED,
)

if TYPE_CHECKING:
    import pyhighlights.components.models.spp.base
    import pyhighlights.components.models.spp.grounded
    import pyhighlights.utility.losses

GROUNDED_COMPONENT = "pyhighlights.components.models.spp.grounded.GroundedSPP"


@register_class(
    key=ENTAILMENT_COMPARER,
    component="pyhighlights.components.models.spp.grounded.EntailmentComparer",
)
class EntailmentComparerConfig(Configuration):
    """A directed judgement over ``[u; v; u - v; u * v]``.

    ``input_size`` is not a parameter: the model passes its backbone's width,
    the same way a selector and a predictor are sized.
    """

    hidden_sizes: List[int] = Param(
        [128],
        description=(
            "Widths of the hidden layers of the MLP that maps "
            "``[u; v; u - v; u * v]`` to two link logits."
        ),
    )


@register_class(key=GRU_GROUNDED, component=GROUNDED_COMPONENT)
class GRUGroundedConfig(SPPModelConfig):
    """Select-then-predict grounded in a corpus's knowledge base.

    Four terms rather than three. The classification scores the label that
    the named entries give. The two readability penalties are the ones every
    SPP model carries, over the union of every pair's input-side highlight,
    so they bound each pair. The fourth scores which entries were named,
    against the gold links. Without it, the comparer learns the links from
    the classification alone, and they are latent.

    The knowledge sparsity term is registered and left out of the default
    list: its target is the mean share of a base that one example
    instantiates, which differs per corpus. A study that wants it states its
    own threshold rather than inheriting a number that fits nothing.
    """

    name: str = Param("grounded")
    predictor: (
        RegistrationKey["pyhighlights.components.models.spp.base.SPPPredictor"] | None
    ) = Param(
        None,
        description=(
            "None: the comparer decides, and the label is positive exactly when "
            "some knowledge entry is named."
        ),
    )
    sample_at_evaluation: bool = Param(
        True,
        description=(
            "Whether validation and test sample the hard Gumbel selection rather "
            "than take the argmax. As FR, the model this one extends with a "
            "knowledge base."
        ),
    )
    repair_empty_selections: bool = Param(
        False,
        description=(
            "Whether a pair whose selection kept no word keeps its highest-"
            "scoring word instead. Off, as in FR, the model this one extends "
            "with a knowledge base."
        ),
    )
    shared_pair_noise: bool = Param(
        True,
        description=(
            "Whether one Gumbel draw per input word serves every knowledge "
            "entry's pair, so that the union keeps a word with the probability "
            "of its likeliest pair instead of growing with the number of entries."
        ),
    )
    comparer: RegistrationKey[
        "pyhighlights.components.models.spp.grounded.SPPComparer"
    ] = Param(
        ENTAILMENT_COMPARER,
        description=(
            "Registration key of the comparer that scores whether an input "
            "highlight instantiates a knowledge highlight."
        ),
    )
    losses: List[RegistrationKey["pyhighlights.utility.losses.Loss"]] = Param(
        [CLASSIFICATION_LOSS, PAIR_SPARSITY_LOSS, PAIR_CONTIGUITY_LOSS, KNOWLEDGE_LOSS]
    )


@register_class(key=TRANSFORMER_GROUNDED, component=GROUNDED_COMPONENT)
class TransformerGroundedConfig(GRUGroundedConfig):
    selector_backbones: RegistrationKey[
        "pyhighlights.components.models.spp.base.SPPBackbone"
    ] = Param(TRANSFORMER_BACKBONE)


__all__ = [
    "EntailmentComparerConfig",
    "GRUGroundedConfig",
    "KNOWLEDGE_SPARSITY_LOSS",
    "TransformerGroundedConfig",
]
