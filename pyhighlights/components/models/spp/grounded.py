"""Select-then-predict grounded in a knowledge base.

A corpus may explain its labels with free text rather than with spans. The
ToS-100 corpus of Ruggeri, Lagioia, Lippi and Torroni, 2022, *Detecting and
explaining unfairness in consumer contracts through memory networks*,
Artificial Intelligence and Law 30(1), 59-92,
<https://doi.org/10.1007/s10506-021-09288-2>, records which legal rationales
make a clause unfair, but not which words carry them. The rationales are the
knowledge base ``K = {k_1, ..., k_M}``. Grounding means answering which of
them a given input instantiates, which is a discrete and checkable output.

For every pair ``(x, k_i)`` a highlight pair ``(h_i, h_k_i)`` is extracted: the
words of the input that match the entry, and the words of the entry that match
the input. A comparer scores each pair, and those scores name the subset
``K_x``. The predictor reads the union of the input-side highlights and
classifies from that alone, so the select-then-predict guarantee is unchanged.

:doc:`/models/grounded` describes the model in full.
"""

from __future__ import annotations

import abc
from typing import Dict, List, Tuple

import torch as th
from cinnamon.registry import RegistrationKey, Registry

from pyhighlights.components.models.base import InputData
from pyhighlights.components.models.spp.base import SPP, SPPBackbone, probability
from pyhighlights.components.models.spp.data import GroundedSPPOutput
from pyhighlights.components.models.spp.implementations import mlp


def union_logits(pair_logits: th.Tensor, gate: th.Tensor) -> th.Tensor:
    """The logits of the gated union, ``[B, T, 2]`` from ``[B, M, T, 2]``.

    Both logits of a word come from the open pair with the largest keep
    margin, so their argmax keeps a word exactly when some open pair's argmax
    keeps it. A maximum per class would mix pairs, and a loss on the union
    would then train an entry's pair to keep a word that entry does not
    concern. A word no open pair reaches, because every gate of its example
    is closed, gets a drop logit far above its keep logit.
    """
    closed = gate.detach() <= 0
    margin = (pair_logits[..., 1] - pair_logits[..., 0]).masked_fill(
        closed.unsqueeze(-1), -th.inf
    )
    keeper = margin.argmax(dim=1, keepdim=True).unsqueeze(-1)
    index = keeper.expand(-1, -1, -1, pair_logits.shape[-1])
    kept = pair_logits.gather(1, index).squeeze(1)
    nothing = closed.all(dim=1).view(-1, 1, 1)
    dropped = th.stack([kept[..., 0], kept[..., 0] - 1e4], dim=-1)
    return th.where(nothing, dropped, kept)


class SPPComparer(th.nn.Module, abc.ABC):
    """Scores whether an input highlight instantiates a knowledge highlight."""

    @abc.abstractmethod
    def forward(self, states: th.Tensor, knowledge: th.Tensor) -> th.Tensor:
        """Return link logits shaped ``[B, M, 2]`` from two ``[B, M, D]`` pools."""


class EntailmentComparer(SPPComparer):
    """A directed judgement over ``[u; v; u - v; u * v]``.

    The relation between an input and an entry is instantiation, not
    similarity: the input states a fact, and the entry states the rule the
    fact may instantiate. The scorer is therefore directed, and ``u - v`` is
    what makes it so. ``|u - v|`` would restore the symmetry this exists to
    break.
    """

    def __init__(self, input_size: int, hidden_sizes: List[int]):
        super().__init__()
        self.comparer = mlp([4 * input_size, *hidden_sizes, 2])

    def forward(self, states: th.Tensor, knowledge: th.Tensor) -> th.Tensor:
        return self.comparer(
            th.cat(
                [
                    states,
                    knowledge,
                    states - knowledge,
                    states * knowledge,
                ],
                dim=-1,
            )
        )


class GroundedSPP(SPP):
    """Select-then-predict over an input and a knowledge base.

    One selector instance serves both sides. The input is read conditioned on
    each knowledge entry and each entry conditioned on the input, and the same
    encoder reads both. Conditioning concatenates the partner's pooled state
    onto the states being scored, which is why the selector is built at twice
    a backbone's output size.

    The knowledge base is a property of the corpus, not of a sample: the same
    entries serve every example of a run. It arrives once through
    :meth:`load_knowledge` and is encoded once per step, so the cost is two
    encoder passes per batch whatever ``M`` is.

    What the predictor reads is the union of the input-side highlights of
    the entries the gate names, as a memory network reads the memories it
    attends to. The gate is a hard Gumbel over the comparer's logits with a
    straight-through gradient, so the classification trains the comparer
    as well as the knowledge loss, and without that loss it trains it alone.
    """

    def __init__(
        self,
        comparer: RegistrationKey[SPPComparer],
        shared_pair_noise: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.shared_pair_noise = shared_pair_noise
        if len(self.selectors) != 1:
            raise ValueError("GroundedSPP requires exactly one selector")
        self.comparer = Registry.from_key(
            comparer,
            expected_type=SPPComparer,
            input_size=self.selector_backbone.output_size,
        )
        # Not a buffer and not a parameter. The base is text the corpus already
        # ships, so a checkpoint carrying it would store a copy of the corpus
        # and refuse to load into a run configured with a different one. It is
        # moved onto the module's device the first time it is read.
        self._knowledge: InputData | None = None

    def selector_input_size(self, backbone: SPPBackbone) -> int:
        """Twice the width: a selector reads states beside the partner's pool."""
        return 2 * backbone.output_size

    def load_knowledge(self, data: InputData) -> None:
        if data.features.shape[0] < 1:
            raise ValueError("a knowledge base needs at least one entry")
        self._knowledge = data

    def knowledge(self) -> InputData:
        """The base, on this module's device.

        Moved on first read rather than registered as a buffer, and cached
        afterwards, so a run pays one host-to-device copy of a few kilobytes.
        """
        if self._knowledge is None:
            raise ValueError(
                f"{self.name}: no knowledge base was loaded. A grounded model "
                "needs a corpus whose loader defines `knowledge()`"
            )
        if self._knowledge.features.device != self.device:
            self._knowledge = self._knowledge.to(self.device)
        return self._knowledge

    @staticmethod
    def pool_selection(states: th.Tensor, selection: th.Tensor) -> th.Tensor:
        """One vector per pair: the mean of the states that pair selected.

        A mean rather than the backbone's own pooling, so that the knowledge
        loss reaches the selection. A recurrent backbone pools with a maximum
        over a boolean mask, which passes no gradient to the mask: the gold
        links then trained the comparer and the encoder but never which words
        a pair selects. The weighted mean is differentiable in the selection,
        and its value is the mean of the selected states, since the forward
        selection is 0 or 1. A pair that selected nothing pools to zeros. The
        predictor still reads the union with the backbone's own pooling.
        """
        weights = selection.unsqueeze(-1)
        return (states * weights).sum(dim=-2) / weights.sum(dim=-2).clamp_min(1)

    def pairs(
        self, data: InputData, knowledge: InputData
    ) -> Tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        """Highlight pairs for every ``(x, k_i)``, and the logits behind them.

        Two encoder passes: the batch once and the base once. Everything after
        them is a head over states already computed, which is what makes
        scoring all ``M`` entries affordable and a retrieval step unnecessary.
        """
        backbone, selector = self.selector_backbone, self.selectors[0]

        states = self.to_words(
            backbone.encode(data.features, self.encoder_mask(data)), data
        )
        entries = self.to_words(
            backbone.encode(knowledge.features, self.encoder_mask(knowledge)),
            knowledge,
        )
        valid = self.selection_valid(data)
        entry_valid = self.selection_valid(knowledge)
        pooled = backbone.pool(states, valid)
        entry_pooled = backbone.pool(entries, entry_valid)

        batch, width, size = states.shape
        entries_count, entry_width, _ = entries.shape
        shape = (batch, entries_count)

        # ponytail: the conditioned states are materialised as [B, M, T, 2D],
        # which is B * M * T * 2D * 4 bytes in float32. Chunk over M, or
        # replace the concatenation with a projected sum, when that exceeds
        # memory.
        pair_logits = selector(
            th.cat(
                [
                    states.unsqueeze(1).expand(*shape, width, size),
                    entry_pooled.view(1, entries_count, 1, size).expand(
                        *shape, width, size
                    ),
                ],
                dim=-1,
            )
        )
        entry_logits = selector(
            th.cat(
                [
                    entries.unsqueeze(0).expand(*shape, entry_width, size),
                    pooled.view(batch, 1, 1, size).expand(*shape, entry_width, size),
                ],
                dim=-1,
            )
        )

        pair_valid = valid.unsqueeze(1).expand(*shape, width)
        entry_pair_valid = entry_valid.unsqueeze(0).expand(*shape, entry_width)
        pair_mask = self.repair_empty(
            pair_logits,
            self.pair_activation(pair_logits) * pair_valid,
            pair_valid,
        )
        entry_mask = self.repair_empty(
            entry_logits,
            self.select_activation(entry_logits) * entry_pair_valid,
            entry_pair_valid,
        )

        scores = self.comparer(
            self.pool_selection(
                states.unsqueeze(1).expand(*shape, width, size), pair_mask
            ),
            self.pool_selection(
                entries.unsqueeze(0).expand(*shape, entry_width, size), entry_mask
            ),
        )
        return pair_logits, pair_mask, entry_mask, scores

    def pair_activation(self, pair_logits: th.Tensor) -> th.Tensor:
        """The input-side selection of every pair, ``[B, M, T]``.

        With ``shared_pair_noise``, one Gumbel draw per word of the input
        serves all ``M`` pairs. Each pair still keeps a word with its own
        probability, since its logits are its own. What the shared draw
        changes is the union: a word is in it exactly when the pair with the
        largest keep margin keeps it, so its probability is the largest of
        the pairs' rather than ``1 - prod(1 - p_i)``. With independent draws
        the union of many pairs keeps nearly every word at initialisation,
        and the sparsity term on it drives every pair towards keeping
        nothing. Without the flag, every pair draws its own noise, as
        :meth:`select_activation` does.
        """
        if not self.shared_pair_noise or not (
            self.training or self.sample_at_evaluation
        ):
            return self.select_activation(pair_logits)
        # The noise `gumbel_softmax` draws, on a pair axis of one.
        gumbels = -th.empty_like(pair_logits[:, :1]).exponential_().log()
        soft = th.softmax((pair_logits + gumbels) / self.temperature, dim=-1)
        hard = th.nn.functional.one_hot(soft.argmax(dim=-1), soft.shape[-1])
        return (hard.to(soft.dtype) - soft.detach() + soft)[..., 1]

    def forward(self, data: InputData) -> GroundedSPPOutput:
        knowledge = self.knowledge()
        pair_logits, pair_mask, entry_mask, scores = self.pairs(data, knowledge)

        # The gate keeps `select_activation` and drops the empty-selection
        # repair that comes with it: an empty knowledge set is the correct
        # answer for an example nothing explains, and repairing it would invent
        # a reason for every one of them.
        gate = self.select_activation(scores)

        # Gated: only the pairs of the entries the gate names reach the
        # predictor. The gate is straight-through, so the classification
        # reaches the comparer through it. An example that names no entry
        # reads an empty union, which a predictor pools to the same zeros for
        # every input.
        highlight_mask = (pair_mask * gate.unsqueeze(-1)).amax(dim=1)
        highlight_logits = union_logits(pair_logits, gate)

        return GroundedSPPOutput(
            class_logits=self.predict(
                data=data, highlight_mask=highlight_mask
            ).unsqueeze(1),
            highlight_logits=highlight_logits.unsqueeze(1),
            highlight_mask=highlight_mask.unsqueeze(1),
            knowledge_logits=scores.unsqueeze(1),
            knowledge_score=(scores[..., 1] - scores[..., 0]).unsqueeze(1),
            knowledge_mask=gate.unsqueeze(1),
            knowledge_valid=th.ones_like(gate).unsqueeze(1),
            pair_highlight_mask=pair_mask.unsqueeze(1),
            knowledge_highlight_mask=entry_mask.unsqueeze(1),
        )

    def faithfulness(
        self, input_data: InputData, output_data: GroundedSPPOutput
    ) -> Dict[str, th.Tensor]:
        """Token-level terms, and the two the knowledge axis adds.

        Writing ``K`` for the whole base and ``K_x`` for the entries the model
        named:

        .. code-block:: text

           rationale sufficiency       = p(y_hat | x, K) - p(y_hat | x, K_x)
           rationale comprehensiveness = p(y_hat | x, K) - p(y_hat | x, K \\ K_x)

        Both follow the token-level convention of
        :mod:`pyhighlights.components.faithfulness`: reference minus
        restricted. Lower sufficiency is better, and higher comprehensiveness
        is better. A model whose rationale comprehensiveness is near zero
        predicts the same thing when the entries it named are taken away, so
        its grounding does not carry the prediction.

        The predictor reads the pairs of ``K_x``, so ``p(y_hat | x, K_x)`` is
        the model's own output and is read off ``output_data``. The other two
        passes restrict which pairs enter the union: every pair for ``K``, and
        the pairs of the entries the gate closed for ``K \\ K_x``.

        An example that named nothing leaves the first union empty, which the
        backbones pool to zeros. That measures a model that grounded the
        example in nothing, and is not a case to repair.
        """
        terms = super().faithfulness(input_data, output_data)
        head = self.reported(output_data)
        gate = head.knowledge_mask.unsqueeze(-1)
        pairs = head.pair_highlight_mask

        predicted = head.class_logits.argmax(dim=-1)
        on_named = probability(head.class_logits, predicted)
        on_base = probability(
            self.predict(data=input_data, highlight_mask=pairs.amax(dim=1)),
            predicted,
        )
        on_rest = probability(
            self.predict(
                data=input_data, highlight_mask=(pairs * (1 - gate)).amax(dim=1)
            ),
            predicted,
        )
        return {
            **terms,
            "rationale_sufficiency": on_base - on_named,
            "rationale_comprehensiveness": on_base - on_rest,
        }
