"""Criterion registrations and the bindings that feed them named fields."""

from typing import TYPE_CHECKING, List

from cinnamon.configuration import Configuration, Param
from cinnamon.registry import RegistrationKey, register_class

from pyhighlights.configurations.keys import (
    ALIGNMENT_CLASSIFICATION_LOSS,
    CLASSIFICATION_LOSS,
    COMPLEMENT_CLASSIFICATION_LOSS,
    CONTIGUITY_LOSS,
    CONTIGUITY_PENALTY,
    CROSS_ENTROPY,
    DISCREPANCY_LOSS,
    FULL_CLASSIFICATION_LOSS,
    GUIDE_LOSS,
    HIGHLIGHT_LOSS,
    JS_DIV,
    JSD_LOSS,
    KL_DIV,
    KNOWLEDGE_BCE,
    KNOWLEDGE_LOSS,
    KNOWLEDGE_SPARSITY_LOSS,
    KNOWLEDGE_SUPERVISION_LOSS,
    MASKED_BCE,
    MASKED_CROSS_ENTROPY,
    PAIR_CONTIGUITY_LOSS,
    PAIR_SPARSITY_LOSS,
    REMAINING_DISCREPANCY_LOSS,
    SPARSITY_LOSS,
    SPARSITY_PENALTY,
)

if TYPE_CHECKING:
    import torch

LOSS_COMPONENT = "pyhighlights.utility.losses.Loss"


@register_class(key=CROSS_ENTROPY, component="pyhighlights.utility.losses.CrossEntropy")
class CrossEntropyConfig(Configuration):
    """Cross entropy, weighted per class where a corpus needs it."""

    weight: List[float] | None = Param(
        None,
        description=(
            "One weight per class, or ``None`` for an unweighted loss. A heavily "
            "imbalanced corpus is answered correctly by a model that never "
            "predicts the rare class, so its weights belong to its configuration."
        ),
    )
    ignore_index: int = Param(
        -100,
        description="Target value of an example the loss skips.",
    )


@register_class(
    key=MASKED_CROSS_ENTROPY, component="pyhighlights.utility.losses.MaskedCrossEntropy"
)
class MaskedCrossEntropyConfig(Configuration):
    """Cross entropy over valid, labelled positions of any axis."""

    weight: List[float] | None = Param(
        None,
        description=(
            "One weight per class for an axis whose classes are imbalanced, or "
            "``None`` for an unweighted loss. The knowledge axis typically is "
            "imbalanced, since an example instantiates few entries of a base and "
            "many examples instantiate none."
        ),
    )
    ignore_index: int = Param(
        -1,
        description=(
            "Target value that marks a position without annotation, which the "
            "loss skips."
        ),
    )


@register_class(
    key=KNOWLEDGE_BCE, component="pyhighlights.utility.losses.MaskedBinaryCrossEntropy"
)
class KnowledgeBCEConfig(Configuration):
    """A binary criterion carrying one positive weight per knowledge entry."""

    ignore_index: int = Param(
        -1,
        description=(
            "Target value that marks a position without annotation, which the "
            "loss skips."
        ),
    )
    pos_weight: List[float] | None = Param(
        None,
        description=(
            "One factor per knowledge entry multiplying the cost of missing a "
            "positive there, or ``None`` for no weighting. ``ClassWeightsTask`` "
            "with ``KNOWLEDGE_WEIGHTS`` computes them from a split and writes "
            "them to its results, and a study copies them here."
        ),
    )


@register_class(
    key=MASKED_BCE, component="pyhighlights.utility.losses.MaskedBinaryCrossEntropy"
)
class MaskedBCEConfig(Configuration):
    """One independent decision per position of the axis being scored."""

    ignore_index: int = Param(
        -1,
        description=(
            "Target value that marks a position without annotation, which the "
            "loss skips."
        ),
    )
    pos_weight: List[float] | None = Param(
        None,
        description=(
            "One factor per position of the scored axis multiplying the cost of "
            "missing a positive there, or ``None`` for no weighting."
        ),
    )


@register_class(key=KL_DIV, component="pyhighlights.utility.losses.KLDiv")
class KLDivConfig(Configuration):
    pass


@register_class(key=JS_DIV, component="pyhighlights.utility.losses.JSDiv")
class JSDivConfig(Configuration):
    pass


@register_class(
    key=CONTIGUITY_PENALTY, component="pyhighlights.utility.losses.ContiguityPenalty"
)
class ContiguityPenaltyConfig(Configuration):
    pass


@register_class(
    key=SPARSITY_PENALTY, component="pyhighlights.utility.losses.SparsityPenalty"
)
class SparsityPenaltyConfig(Configuration):
    threshold: float = Param(
        0.15,
        ge=0.0,
        le=1.0,
        description=(
            "Target selection rate, from 0 to 1. The penalty is the absolute "
            "distance between the selection rate of the batch and this value."
        ),
    )


@register_class(key=CLASSIFICATION_LOSS, component=LOSS_COMPONENT)
class LossConfig(Configuration):
    """Binds a criterion to the namespace fields it scores."""

    name: str = Param(
        "classification",
        description="Name the loss term is logged under, as ``{split}_{name}``.",
    )
    loss: RegistrationKey["torch.nn.Module"] = Param(
        CROSS_ENTROPY,
        description="Registration key of the criterion that scores the bound fields.",
    )
    inputs: List[str] = Param(
        ["class_logits", "y_true"],
        description=(
            "Names of the step namespace fields passed to the criterion, in the "
            "order it reads them."
        ),
    )
    coefficient: float = Param(
        1.0,
        ge=0.0,
        description=(
            "Weight of the term in the total loss, 0 or greater since a loss is "
            "something to minimize."
        ),
    )
    enabled: bool = Param(
        True, description="Whether the term is computed and added to the total loss."
    )


@register_class(key=FULL_CLASSIFICATION_LOSS, component=LOSS_COMPONENT)
class FullClassificationLossConfig(LossConfig):
    name: str = Param("full_classification")
    inputs: List[str] = Param(["full_class_logits", "y_true"])


@register_class(key=COMPLEMENT_CLASSIFICATION_LOSS, component=LOSS_COMPONENT)
class ComplementClassificationLossConfig(LossConfig):
    """What the label looks like from everything the highlight left behind."""

    name: str = Param("complement_classification")
    inputs: List[str] = Param(["complement_class_logits", "y_true"])


@register_class(key=ALIGNMENT_CLASSIFICATION_LOSS, component=LOSS_COMPONENT)
class AlignmentClassificationLossConfig(LossConfig):
    """What the label looks like to a module that only ever read full text.

    DAR scores its aligner with this twice: while that module is pretrained on
    the full input, and afterwards on the highlight, where the term is the
    generator's alone.
    """

    name: str = Param("alignment_classification")
    inputs: List[str] = Param(["aligner_class_logits", "y_true"])


@register_class(key=HIGHLIGHT_LOSS, component=LOSS_COMPONENT)
class HighlightLossConfig(LossConfig):
    name: str = Param("highlight")
    loss: RegistrationKey["torch.nn.Module"] = Param(MASKED_CROSS_ENTROPY)
    inputs: List[str] = Param(["highlight_logits", "highlight_true", "mask"])


@register_class(key=KNOWLEDGE_SUPERVISION_LOSS, component=LOSS_COMPONENT)
class KnowledgeSupervisionLossConfig(LossConfig):
    """Told which entries to name, with a weight per entry.

    The same supervision as the term below and a different criterion, for one
    reason: two classes under a cross entropy carry a single positive weight,
    and the knowledge axis needs one per entry. The entry that decides a case
    is frequently the rare one, and a shared weight cannot tell it from the
    entry that fires on half the corpus.

    It scores ``knowledge_score``, the difference of the comparer's two
    logits. The gate is taken from the same quantity, so the term and the gate
    cannot disagree.
    """

    name: str = Param("knowledge")
    loss: RegistrationKey["torch.nn.Module"] = Param(KNOWLEDGE_BCE)
    inputs: List[str] = Param(["knowledge_score", "knowledge_true", "knowledge_valid"])


@register_class(key=KNOWLEDGE_LOSS, component=LOSS_COMPONENT)
class KnowledgeLossConfig(LossConfig):
    """Which knowledge base entries explain this example, against the gold links.

    The one place in a grounded run where a highlight-side claim meets a gold
    standard. ``knowledge_true`` is ``-1`` on an example the corpus does not
    annotate and ``0`` where it annotates that an entry does not apply, so the
    criterion skips the first and scores the second: an empty knowledge set is
    an answer, not a missing label.
    """

    name: str = Param("knowledge")
    loss: RegistrationKey["torch.nn.Module"] = Param(MASKED_CROSS_ENTROPY)
    inputs: List[str] = Param(["knowledge_logits", "knowledge_true", "knowledge_valid"])


@register_class(key=KNOWLEDGE_SPARSITY_LOSS, component=LOSS_COMPONENT)
class KnowledgeSparsityLossConfig(LossConfig):
    """How much of the knowledge base an example is allowed to instantiate.

    The same criterion the token axis uses, bound to the knowledge axis: it
    reads the field names it is given and does not care which axis they are.
    """

    name: str = Param("knowledge_sparsity")
    loss: RegistrationKey["torch.nn.Module"] = Param(SPARSITY_PENALTY)
    inputs: List[str] = Param(["knowledge_mask", "knowledge_valid"])


@register_class(key=SPARSITY_LOSS, component=LOSS_COMPONENT)
class SparsityLossConfig(LossConfig):
    name: str = Param("sparsity")
    loss: RegistrationKey["torch.nn.Module"] = Param(SPARSITY_PENALTY)
    inputs: List[str] = Param(["highlight_mask", "mask"])


@register_class(key=CONTIGUITY_LOSS, component=LOSS_COMPONENT)
class ContiguityLossConfig(LossConfig):
    name: str = Param("contiguity")
    loss: RegistrationKey["torch.nn.Module"] = Param(CONTIGUITY_PENALTY)
    inputs: List[str] = Param(["highlight_mask", "mask"])
    coefficient: float = Param(2.0, ge=0.0)


@register_class(key=PAIR_SPARSITY_LOSS, component=LOSS_COMPONENT)
class PairSparsityLossConfig(SparsityLossConfig):
    """The sparsity term of a grounded model, over the union of every pair.

    Each pair's highlight is a subset of that union, so the term bounds every
    pair. The reported highlight holds the named entries only, and an example
    that names none would leave every pair unbounded there.
    """

    inputs: List[str] = Param(["pair_union_mask", "mask"])


@register_class(key=PAIR_CONTIGUITY_LOSS, component=LOSS_COMPONENT)
class PairContiguityLossConfig(ContiguityLossConfig):
    """The contiguity term of a grounded model, over the union of every pair."""

    inputs: List[str] = Param(["pair_union_mask", "mask"])


@register_class(key=DISCREPANCY_LOSS, component=LOSS_COMPONENT)
class DiscrepancyLossConfig(LossConfig):
    name: str = Param("discrepancy")
    loss: RegistrationKey["torch.nn.Module"] = Param(KL_DIV)
    inputs: List[str] = Param(["class_logits", "full_class_logits"])


@register_class(key=REMAINING_DISCREPANCY_LOSS, component=LOSS_COMPONENT)
class RemainingDiscrepancyLossConfig(DiscrepancyLossConfig):
    """MRD's criterion: the complement should stop looking like the whole input.

    Scored between the complement and the full input rather than between the
    highlight and the full input, and **maximized**. It is the one term in the
    library a model wants large, which is what the negative coefficient says.
    A coefficient is otherwise non-negative, since a loss is otherwise
    something to minimize.
    """

    name: str = Param("remaining_discrepancy")
    inputs: List[str] = Param(["complement_class_logits", "full_class_logits"])
    coefficient: float = Param(
        -1.0,
        ge=None,
        description=(
            "Weight of the term in the total loss. Negative, because this is the "
            "one term a model maximizes."
        ),
    )


@register_class(key=GUIDE_LOSS, component=LOSS_COMPONENT)
class GuideLossConfig(LossConfig):
    name: str = Param("guide")
    loss: RegistrationKey["torch.nn.Module"] = Param(MASKED_BCE)
    inputs: List[str] = Param(["selection_logits", "guide_target", "mask"])


@register_class(key=JSD_LOSS, component=LOSS_COMPONENT)
class JSDLossConfig(LossConfig):
    name: str = Param("jsd")
    loss: RegistrationKey["torch.nn.Module"] = Param(JS_DIV)
    inputs: List[str] = Param(["class_logits", "guider_class_logits"])
