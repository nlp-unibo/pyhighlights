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
what the input's highlight kept. A comparer reads the two highlights and names
the subset ``K_x``. The example is positive exactly when ``K_x`` is not empty,
so the named entries and their highlight pairs are the whole reason for the
label.

:doc:`/models/grounded` describes the model in full.
"""

from __future__ import annotations

import abc
import dataclasses
from typing import Dict, List, Tuple

import torch as th
from cinnamon.registry import RegistrationKey, Registry

from pyhighlights.components.models.base import InputData
from pyhighlights.components.models.spp.base import SPP, SPPBackbone, probability
from pyhighlights.components.models.spp.data import GroundedSPPOutput
from pyhighlights.components.models.spp.implementations import mlp


def bag_logits(scores: th.Tensor) -> th.Tensor:
    """Class logits ``[B, 2]`` from link logits ``[B, M, 2]``.

    The positive logit is the largest link margin and the negative logit is
    zero. The positive class therefore wins exactly when some margin is
    positive, which is exactly when some gate is open. A noisy-OR,
    ``1 - prod(1 - p_i)``, approaches one as ``M`` grows, and it can call an
    example positive while every gate is closed.
    """
    best = (scores[..., 1] - scores[..., 0]).amax(dim=1)
    return th.stack([th.zeros_like(best), best], dim=-1)


def repeated(data: InputData, times: int, interleave: bool) -> InputData:
    """Every tensor field of ``data``, repeated along the batch axis.

    Interleaved, ``[x_0, x_0, x_1, x_1]``, for the batch beside every entry.
    Tiled, ``[k_0, k_1, k_0, k_1]``, for the base beside every example. Both
    put the pair ``(b, i)`` at row ``b * M + i``.
    """

    def repeat(tensor: th.Tensor) -> th.Tensor:
        if interleave:
            return tensor.repeat_interleave(times, dim=0)
        return tensor.repeat(times, *[1] * (tensor.dim() - 1))

    return dataclasses.replace(
        data,
        **{
            name: repeat(value)
            for name, value in vars(data).items()
            if isinstance(value, th.Tensor)
        },
    )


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

    The model has no class head. The comparer reads both highlights of a
    pair through the predictor backbone's masked pass, so a word a pair did
    not select reaches no state the comparer sees. Its link margins name
    ``K_x``, and :func:`bag_logits` makes the example positive exactly when
    ``K_x`` is not empty. The classification loss and the knowledge loss
    both train the comparer through those margins. Without the knowledge
    loss, the links it names are latent.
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
        # An entry's highlight is selected beside the predictor backbone's
        # reading of the input's highlight, at the width the selector was
        # built for.
        if self.predictor_backbone.output_size != self.selector_backbone.output_size:
            raise ValueError(
                "GroundedSPP needs a predictor backbone as wide as its selector "
                f"backbone, and has {self.predictor_backbone.output_size} and "
                f"{self.selector_backbone.output_size}"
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

    def entry_states(self, knowledge: InputData) -> th.Tensor:
        """The base's word states, ``[M, T_k, D]``, read by the selector backbone."""
        return self.to_words(
            self.selector_backbone.encode(
                knowledge.features, self.encoder_mask(knowledge)
            ),
            knowledge,
        )

    def read(self, data: InputData, selection: th.Tensor) -> th.Tensor:
        """One pooled state per pair, ``[B, M, D]``, from its highlight alone.

        The predictor backbone's masked pass, which every SPP predictor reads
        through. ``data`` holds one row per pair, at ``b * M + i``.
        """
        batch, count, width = selection.shape
        pooled = self.predict(
            data=data,
            highlight_mask=selection.reshape(batch * count, width),
            predictor=th.nn.Identity(),
        )
        return pooled.view(batch, count, -1)

    def pairs(
        self, data: InputData, knowledge: InputData
    ) -> Tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        """Highlight pairs for every ``(x, k_i)``, and the logits behind them.

        Each input-side highlight is selected beside the entry's pooled state.
        :meth:`link` selects the entry-side highlights and scores the pairs.
        """
        backbone, selector = self.selector_backbone, self.selectors[0]

        states = self.to_words(
            backbone.encode(data.features, self.encoder_mask(data)), data
        )
        entries = self.entry_states(knowledge)
        valid = self.selection_valid(data)
        entry_pooled = backbone.pool(entries, self.selection_valid(knowledge))

        batch, width, size = states.shape
        shape = (batch, entries.shape[0])

        # ponytail: the conditioned states are materialised as [B, M, T, 2D],
        # which is B * M * T * 2D * 4 bytes in float32. Chunk over M, or
        # replace the concatenation with a projected sum, when that exceeds
        # memory.
        pair_logits = selector(
            th.cat(
                [
                    states.unsqueeze(1).expand(*shape, width, size),
                    entry_pooled.view(1, shape[1], 1, size).expand(*shape, width, size),
                ],
                dim=-1,
            )
        )
        pair_valid = valid.unsqueeze(1).expand(*shape, width)
        pair_mask = self.repair_empty(
            pair_logits,
            self.pair_activation(pair_logits) * pair_valid,
            pair_valid,
        )
        entry_mask, scores = self.link(data, knowledge, entries, pair_mask)
        return pair_logits, pair_mask, entry_mask, scores

    def link(
        self,
        data: InputData,
        knowledge: InputData,
        entries: th.Tensor,
        pair_mask: th.Tensor,
    ) -> Tuple[th.Tensor, th.Tensor]:
        """Entry-side highlights and link logits, from the input-side highlights.

        An entry's highlight is selected beside the reading of its pair's
        input-side highlight, not beside the whole input. What the entry-side
        selection and the comparer know of the input is what the pair kept.
        """
        batch, count, _ = pair_mask.shape
        entry_width, size = entries.shape[1:]
        shape = (batch, count, entry_width)

        read = self.read(repeated(data, count, interleave=True), pair_mask)
        entry_logits = self.selectors[0](
            th.cat(
                [
                    entries.unsqueeze(0).expand(*shape, size),
                    read.unsqueeze(2).expand(*shape, read.shape[-1]),
                ],
                dim=-1,
            )
        )
        entry_valid = self.selection_valid(knowledge).unsqueeze(0).expand(*shape)
        entry_mask = self.repair_empty(
            entry_logits,
            self.select_activation(entry_logits) * entry_valid,
            entry_valid,
        )
        scores = self.comparer(
            read, self.read(repeated(knowledge, batch, interleave=False), entry_mask)
        )
        return entry_mask, scores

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
        margin = scores[..., 1] - scores[..., 0]

        # Thresholded rather than sampled, so that an entry is named exactly
        # when its margin is positive, and the label from `bag_logits` agrees
        # with `K_x` on every example. The comparer learns through the margins
        # directly, so the gate carries no gradient. It is not repaired when
        # it comes out empty: an empty set is the answer for a negative example.
        gate = (margin > 0).to(margin.dtype)

        return GroundedSPPOutput(
            class_logits=bag_logits(scores).unsqueeze(1),
            highlight_logits=union_logits(pair_logits, gate).unsqueeze(1),
            highlight_mask=(pair_mask * gate.unsqueeze(-1)).amax(dim=1).unsqueeze(1),
            knowledge_logits=scores.unsqueeze(1),
            knowledge_score=margin.unsqueeze(1),
            knowledge_mask=gate.unsqueeze(1),
            knowledge_valid=th.ones_like(gate).unsqueeze(1),
            pair_highlight_mask=pair_mask.unsqueeze(1),
            knowledge_highlight_mask=entry_mask.unsqueeze(1),
            pair_union_mask=pair_mask.amax(dim=1).unsqueeze(1),
        )

    def faithfulness(
        self, input_data: InputData, output_data: GroundedSPPOutput
    ) -> Dict[str, th.Tensor]:
        """Per-sample sufficiency and comprehensiveness, read through the links.

        The decision is whether some entry links, so both reference passes
        score the links again with every pair's input-side highlight replaced.
        ``p(y_hat | x)`` replaces it with the whole input, and the complement
        with what the pair left out. The entry-side highlights are selected
        again, because they are selected beside the input-side ones.

        No rationale-level term is reported. The label is positive exactly
        when ``K_x`` is not empty, so restricting the base to ``K_x`` keeps the
        decision, and restricting it to ``K \\ K_x`` keeps only closed
        entries. Both terms would measure that construction, not the model.
        """
        head = self.reported(output_data)
        predicted = head.class_logits.argmax(dim=-1)
        knowledge = self.knowledge()
        entries = self.entry_states(knowledge)
        pairs = head.pair_highlight_mask
        valid = self.selection_valid(input_data).to(pairs.dtype)
        valid = valid.unsqueeze(1).expand_as(pairs)

        def on(selection: th.Tensor) -> th.Tensor:
            _, scores = self.link(input_data, knowledge, entries, selection)
            return probability(bag_logits(scores), predicted)

        on_highlight = probability(head.class_logits, predicted)
        on_full = on(valid)
        return {
            "sufficiency": on_full - on_highlight,
            "comprehensiveness": on_full - on(valid * (1 - pairs)),
        }
