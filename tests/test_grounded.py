"""Grounded SPP: a highlight pair per knowledge entry, and the subset named.

Three of the decisions these pin are load-bearing, and none is visible from
the shapes. The label is positive **exactly when** the comparer names some
entry. The comparer reads each pair's highlights **alone**, so a word no pair
kept cannot move a link. The gate is **not** repaired when it comes out empty.
"""

from pathlib import Path

import pytest
import torch as th
from cinnamon.registry import Registry

import pyhighlights
from pyhighlights.components.data import (
    HighlightCollator,
    HighlightExample,
    VocabularyTokenizer,
)
from pyhighlights.components.models.base import InputData
from pyhighlights.configurations.keys import GRU_GROUNDED

VOCABULARY = {word: index + 2 for index, word in enumerate("a b c d e f".split())}
ENTRIES = [["a", "b"], ["c", "d"], ["e"]]


def build_registry():
    Registry.build(directory=Path(pyhighlights.__file__).parent)


def collate(examples, knowledge_size=None):
    collator = HighlightCollator(
        VocabularyTokenizer(VOCABULARY), knowledge_size=knowledge_size
    )
    return collator(examples)


def grounded(**kwargs):
    build_registry()
    th.manual_seed(0)
    model = Registry.from_key(GRU_GROUNDED, **kwargs)
    model.load_knowledge(
        collate(
            [HighlightExample(index, tokens, 0) for index, tokens in enumerate(ENTRIES)]
        )
    )
    return model


def batch():
    return collate(
        [
            HighlightExample(0, ["a", "b", "c", "d"], 1, knowledge=[0, 1]),
            HighlightExample(1, ["e", "f"], 0, knowledge=[]),
        ],
        knowledge_size=len(ENTRIES),
    )


def shut(model, open_logit):
    """Every gate open at a positive ``open_logit``, closed at a negative one."""
    with th.no_grad():
        for parameter in model.comparer.parameters():
            parameter.zero_()
        model.comparer.comparer[-1].bias.copy_(th.tensor([-open_logit, open_logit]))


def test_a_selector_reads_the_states_and_the_partner_beside_them():
    """Conditioning is a concatenation, which is why there is no new contract.

    The partner's pooled state is appended to the states being scored, so an
    ordinary ``SPPSelector`` becomes a conditioned one at twice the width and
    every registered implementation works unchanged.
    """
    model = grounded()

    assert model.selector_input_size(model.selector_backbone) == (
        2 * model.selector_backbone.output_size
    )
    assert model.selectors[0].selector[0].in_features == (
        2 * model.selector_backbone.output_size
    )


def test_a_grounded_model_without_a_knowledge_base_says_so():
    build_registry()
    model = Registry.from_key(GRU_GROUNDED)

    with pytest.raises(ValueError, match="no knowledge base was loaded"):
        model.knowledge()


def test_the_output_keeps_one_highlight_pair_per_entry():
    """The experts' object: what was proposed against each entry, not the union.

    A reader of one example wants the highlight the model drew against
    every entry, and for an example nothing explains that is the only way to
    see why none of them fired.
    """
    model = grounded()
    data = batch()
    model.train()

    output = model(data)
    entries, width = len(ENTRIES), data.mask.shape[1]
    entry_width = model.knowledge().mask.shape[1]

    assert output.pair_highlight_mask.shape == (2, 1, entries, width)
    assert output.knowledge_highlight_mask.shape == (2, 1, entries, entry_width)
    assert output.knowledge_logits.shape == (2, 1, entries, 2)
    assert output.knowledge_mask.shape == (2, 1, entries)
    # The head axis every other SPP output carries, so `reported`, the
    # metrics and `unbind` treat a grounded output as an ordinary one.
    assert output.class_logits.shape[1] == 1
    assert output.highlight_mask.shape == (2, 1, width)


def test_the_label_is_positive_exactly_when_an_entry_is_named():
    """``K_x`` is the whole reason for the label, in training and evaluation.

    The gate is a threshold on the margin the class logits are taken from,
    so the two cannot disagree, whatever the selections sampled.
    """
    model = grounded()
    data = batch()

    for training in (True, False):
        model.train(training)
        for open_logit in (-10.0, 10.0, None):
            if open_logit is not None:
                shut(model, open_logit)
            with th.no_grad():
                head = next(model(data).unbind(dim=1))
            positive = head.class_logits.argmax(dim=-1) == 1
            assert th.equal(positive, head.knowledge_mask.bool().any(dim=-1))

    shut(model, -10.0)
    with th.no_grad():
        closed = next(model(data).unbind(dim=1))
    assert closed.highlight_mask.sum() == 0


def test_a_word_no_pair_kept_does_not_move_a_link():
    """The comparer and the entry-side selection read what the pair kept.

    They read it through the predictor backbone's masked pass, so changing
    a word outside every pair's highlight leaves every link logit unchanged.
    The selector's full-context states would not.
    """
    import dataclasses

    model = grounded(sample_at_evaluation=False)
    data = batch()
    model.eval()
    knowledge = model.knowledge()
    selection = th.zeros(2, len(ENTRIES), data.mask.shape[1])
    selection[:, :, 0] = 1.0
    changed = data.features.clone()
    changed[:, 1] = VOCABULARY["f"]

    with th.no_grad():
        entries = model.entry_states(knowledge)
        _, scores = model.link(data, knowledge, entries, selection)
        _, moved = model.link(
            dataclasses.replace(data, features=changed), knowledge, entries, selection
        )

    assert th.equal(scores, moved)


def test_the_readability_terms_bound_every_pair():
    """They read the union of every pair, not the reported union.

    With every gate closed, the reported highlight is empty. Each pair's
    highlight is still a subset of ``pair_union_mask``, which the sparsity
    and contiguity terms read, so no pair is free to keep the whole input.
    """
    from pyhighlights.utility.losses import compute_losses

    model = grounded(repair_empty_selections=True)
    data = batch()
    model.train()
    shut(model, -10.0)

    head = next(model(data).unbind(dim=1))
    pairs = head.pair_highlight_mask
    sparsity = [loss for loss in model.losses if loss.name == "sparsity"]
    _, terms = compute_losses(sparsity, model.namespace(data, head))
    rate = head.pair_union_mask.sum() / data.mask.sum()

    assert head.highlight_mask.sum() == 0
    assert th.equal(head.pair_union_mask, pairs.amax(dim=1))
    assert th.allclose(terms["sparsity"], th.abs(rate - sparsity[0].loss.threshold))


def test_a_grounded_model_has_no_class_head():
    """The comparer decides, so a predictor head would be trained by nothing."""
    model = grounded()

    assert model.predictor is None
    with pytest.raises(ValueError, match="has no predictor"):
        model.predict(data=batch(), highlight_mask=batch().mask.float())


def test_the_classification_alone_trains_the_comparer():
    """Without the knowledge loss, the label still trains the link margins."""
    model = grounded()
    data = batch()
    model.train()
    model.losses = th.nn.ModuleList(
        [loss for loss in model.losses if loss.name != "knowledge"]
    )

    loss, _ = model.compute_loss(input_data=data, output_data=model(data))
    loss.backward()

    gradients = [p.grad for p in model.comparer.parameters()]
    assert all(g is not None for g in gradients)
    assert sum(float(g.abs().sum()) for g in gradients) > 0


def test_an_empty_knowledge_set_is_kept_rather_than_repaired():
    """``K_x = {}`` is the right answer for an example nothing explains.

    The token axis repairs an empty selection, because a predictor handed
    nothing learns a constant. The knowledge axis must not: repairing it would
    invent a reason for every example that has none, and those are the
    majority of the corpora this is for.
    """
    model = grounded()
    data = batch()
    model.eval()

    with th.no_grad():
        for parameter in model.comparer.parameters():
            parameter.zero_()
        model.comparer.comparer[-1].bias.copy_(th.tensor([10.0, -10.0]))
    head = next(model(data).unbind(dim=1))

    assert head.knowledge_mask.sum() == 0


def test_repair_keeps_one_position_per_pair_not_one_per_sample():
    """The repair runs on the last axis, so a pair axis in front is fine.

    Grounded models repair one selection per ``(sample, entry)`` pair, and
    ``select`` goes through the same code, so the two cannot drift.
    """
    model = grounded(repair_empty_selections=True)
    logits = th.zeros(2, 3, 4, 2)
    logits[..., 1] = th.tensor([1.0, 5.0, 2.0, 0.0])
    valid = th.ones(2, 3, 4)

    repaired = model.repair_empty(logits, th.zeros(2, 3, 4), valid)

    assert repaired.shape == (2, 3, 4)
    # `hard + scores - scores.detach()` keeps the gradient path open and
    # cancels to one only up to floating point.
    assert th.allclose(repaired.sum(dim=-1), th.ones(2, 3))
    assert th.equal(repaired.argmax(dim=-1), th.ones(2, 3, dtype=th.long))


def test_the_links_train_the_comparer(tmp_path):
    """One step moves the gate towards the gold links, and the loop closes.

    The comparer is what the gold annotation supervises. Without that term it
    learns how often each entry fires and stops reading its inputs, which is
    the degeneracy the memory-network treatment of this corpus needed strong
    supervision to avoid.

    With the repair on. The comparer reads what each pair kept, and on this
    toy batch, without the repair, every pair keeps nothing within the 20
    steps, so the comparer reads zeros for every entry and cannot separate
    them.
    """
    model = grounded(repair_empty_selections=True)
    data = batch()
    model.train()

    before = model(data)
    loss, terms = model.compute_loss(input_data=data, output_data=before)

    assert "knowledge" in terms
    assert th.isfinite(loss)

    optimizer = th.optim.Adam(model.parameters(), lr=0.1)
    for _ in range(20):
        optimizer.zero_grad()
        output = model(data)
        step_loss, _ = model.compute_loss(input_data=data, output_data=output)
        step_loss.backward()
        optimizer.step()

    model.eval()
    with th.no_grad():
        scored = next(model(data).unbind(dim=1)).knowledge_logits

    # The annotated example instantiates entries 0 and 1 and not entry 2; the
    # unannotated one is skipped by the criterion and is not asserted on.
    linked = scored[0, :, 1] - scored[0, :, 0]
    assert linked[0] > linked[2]
    assert linked[1] > linked[2]


def test_an_unannotated_row_is_skipped_rather_than_scored_as_empty():
    """``-1`` is not ``0``, and the criterion has to keep them apart.

    A corpus that annotates no links at all must contribute nothing to this
    term rather than teaching the comparer that nothing ever applies.
    """
    model = grounded()
    unannotated = collate(
        [HighlightExample(0, ["a", "b", "c", "d"], 1)],
        knowledge_size=len(ENTRIES),
    )
    model.train()

    _, terms = model.compute_loss(
        input_data=unannotated, output_data=model(unannotated)
    )

    assert terms["knowledge"] == 0


def test_faithfulness_reads_the_links_and_reports_no_rationale_term():
    """Sufficiency and comprehensiveness, by scoring the links again.

    A rationale-level term would measure the construction: the label is
    positive exactly when ``K_x`` is not empty. With every word kept by
    every pair, the full input is the highlight and sufficiency is zero.
    """
    model = grounded(sample_at_evaluation=False)
    data = batch()
    model.eval()

    with th.no_grad():
        terms = model.faithfulness(data, model(data))
        model.selectors[0].selector[-1].bias.copy_(th.tensor([-50.0, 50.0]))
        everything = model.faithfulness(data, model(data))

    assert set(terms) == {"sufficiency", "comprehensiveness"}
    assert all(value.shape == (2,) for value in terms.values())
    assert th.allclose(everything["sufficiency"], th.zeros(2), atol=1e-6)


def test_the_reported_highlight_is_the_union_of_the_named_pairs():
    """The named pairs and the closed ones partition every pair.

    Their unions together are the union of every pair, and the named one is
    the highlight reported for the example.
    """
    model = grounded()
    data = batch()
    model.eval()

    with th.no_grad():
        head = next(model(data).unbind(dim=1))

    gate = head.knowledge_mask.unsqueeze(-1)
    pairs = head.pair_highlight_mask
    named = (pairs * gate).amax(dim=1)
    rest = (pairs * (1 - gate)).amax(dim=1)

    assert th.equal(named, head.highlight_mask)
    assert th.equal(th.maximum(named, rest), head.pair_union_mask)


def test_the_base_follows_the_module_onto_its_device():
    """It is moved, not registered: a checkpoint should not carry the corpus."""
    model = grounded()

    assert "_knowledge" not in dict(model.named_buffers())
    assert not any("_knowledge" in name for name in model.state_dict())
    assert isinstance(model.knowledge(), InputData)


def test_a_grounded_model_trains_through_a_real_loop(tmp_path):
    """The acceptance criterion: the whole loop closes, not just the forward.

    A task builds the base, the model is moved to its device with the base
    following, Lightning steps it, the metrics read a grounded output through
    `reported`, and a run is written down. The toy corpus annotates no
    links, so the knowledge term contributes nothing here. What this proves
    is the plumbing, and the term itself is scored above.
    """
    from pyhighlights.components.tasks import SPPTask
    from pyhighlights.configurations.keys import TOY

    build_registry()

    class Grounded(SPPTask):
        def knowledge(self):
            return ENTRIES

    task = Grounded(
        loader=TOY,
        model=GRU_GROUNDED,
        save_path=str(tmp_path),
        seeds=[0],
        batch_size=4,
        trainer_args={"max_epochs": 1},
    )
    result = task.run()

    assert result["runs"], "a grounded run wrote nothing down"


def test_link_metrics_score_the_set_and_the_links_separately():
    """Four numbers, because any one of them would hide the others.

    Two entries, chosen so the two averages disagree. Entry 0 is found every
    time; entry 1 is missed once and invented once. Micro weights every link
    equally and reports 0.67; macro averages over entries, and the entry that
    was failed drags it to 0.50. On a real base the failed entry is often the
    rare one that decides a case, which is why both are reported.
    """
    build_registry()
    from pyhighlights.configurations.keys import (
        EMPTY_SET_METRIC,
        EXACT_SET_METRIC,
        LINK_F1_METRIC,
        LINK_MACRO_F1_METRIC,
    )

    values = {
        "knowledge_mask": th.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        "knowledge_true": th.tensor([[1, 0], [1, 1], [0, 0]]),
    }

    scores = {}
    for metric_key in (
        LINK_F1_METRIC,
        LINK_MACRO_F1_METRIC,
        EXACT_SET_METRIC,
        EMPTY_SET_METRIC,
    ):
        bound = Registry.from_key(metric_key)
        bound.update(values)
        scores[bound.name] = float(bound.compute())

    assert scores["link_f1"] == pytest.approx(2 / 3)
    assert scores["link_macro_f1"] == pytest.approx(0.5)
    # Only the first example names exactly its annotated set.
    assert scores["exact_set_match"] == pytest.approx(1 / 3)
    # The one example that instantiates nothing was grounded in entry 1 anyway.
    assert scores["empty_set_accuracy"] == pytest.approx(0.0)


def test_an_unannotated_example_is_skipped_by_the_set_metrics():
    """``-1`` is not an empty set, and scoring it as one would flatter."""
    from pyhighlights.utility.metrics import EmptySetAccuracy, ExactSetMatch

    preds = th.tensor([[0.0, 0.0], [0.0, 0.0]])
    target = th.tensor([[-1, -1], [0, 0]])

    for metric in (ExactSetMatch(), EmptySetAccuracy()):
        metric.update(preds, target)
        assert float(metric.examples) == 1


def test_a_positive_weight_per_entry_is_what_a_shared_one_cannot_do():
    """The reason knowledge supervision needs a binary criterion.

    Two classes under a cross entropy carry one positive weight. The knowledge
    axis needs a different weight per entry, since the entry that decides a
    case is frequently the one that fires on a handful of examples.
    """
    from pyhighlights.utility.losses import MaskedBinaryCrossEntropy

    scores = th.zeros(2, 3)
    gold = th.tensor([[1, 0, 0], [0, 0, 1]])
    valid = th.ones(2, 3)

    flat = MaskedBinaryCrossEntropy()(scores, gold, valid)
    weighted = MaskedBinaryCrossEntropy(pos_weight=[1.0, 1.0, 50.0])(
        scores, gold, valid
    )

    assert weighted > flat

    with pytest.raises(ValueError, match="pos_weight has 2 entries"):
        MaskedBinaryCrossEntropy(pos_weight=[1.0, 1.0])(scores, gold, valid)


def test_the_binary_criterion_skips_what_nobody_annotated():
    """A ``-1`` reaching a binary target is a number, not a label."""
    from pyhighlights.utility.losses import MaskedBinaryCrossEntropy

    scores = th.zeros(2, 2)
    valid = th.ones(2, 2)
    unannotated = MaskedBinaryCrossEntropy()(
        scores, th.tensor([[-1, -1], [-1, -1]]), valid
    )

    assert unannotated == 0


def test_the_supervision_term_reads_the_score_the_gate_came_from():
    """One quantity, so the term and the gate cannot disagree."""
    from pyhighlights.configurations.keys import KNOWLEDGE_SUPERVISION_LOSS

    model = grounded(losses=[KNOWLEDGE_SUPERVISION_LOSS])
    data = batch()
    model.train()

    output = model(data)
    head = next(output.unbind(dim=1))
    loss, terms = model.compute_loss(input_data=data, output_data=output)

    assert th.allclose(
        head.knowledge_score,
        head.knowledge_logits[..., 1] - head.knowledge_logits[..., 0],
    )
    assert "knowledge" in terms
    assert th.isfinite(loss)


def test_a_span_count_separates_two_phrases_from_eight_fragments():
    """A rate cannot, and a lawyer reads phrases.

    Twenty per cent of a document in two spans is readable; the same share
    scattered over eight is not, and they have identical selection rates.
    """
    from pyhighlights.components.analyzers import span_count

    assert span_count([]) == 0
    assert span_count([3, 4, 5]) == 1
    assert span_count([0, 1, 5, 6]) == 2
    assert span_count([6, 5, 1, 0]) == 2


def test_readability_is_reported_per_class_not_pooled():
    """Domain experts asked whether negative highlights differ from positive.

    A pooled average over a split that is overwhelmingly negative reports the
    negative examples' number and calls it the model's.
    """
    import pandas as pd

    from pyhighlights.components.analyzers import readability

    frame = pd.DataFrame(
        {
            "run": ["r", "r", "r"],
            "label": [0, 1, 1],
            "predicted": [0, 1, 1],
            "tokens": [["a", "b", "c", "d"]] * 3,
            "selected": [[0], [0, 1], [0, 1, 3]],
        }
    )
    report = readability(frame)

    assert len(report) == 2
    by_label = {
        int(row): value
        for row, value in zip(report["label"], report[("selection_size", "mean")])
    }
    assert by_label[0] == pytest.approx(1.0)
    assert by_label[1] == pytest.approx(2.5)
    assert readability(pd.DataFrame()).empty


def test_knowledge_weights_are_read_off_the_split_not_typed():
    """One positive weight per entry, and a refusal where there is none.

    An entry no example links to has no frequency to invert, and both a zero
    and an infinity would train something the corpus never showed. This is
    the same refusal `class_weights` already makes.
    """
    import pandas as pd

    from pyhighlights.components.preprocessors import KnowledgeWeights, link_weights

    # Entry 0 fires in one annotated example of three, entry 1 in two.
    assert link_weights([[0], [1], [1], None], entries=2) == [2.0, 0.5]

    frame = pd.DataFrame({"knowledge": [[0], [1], [1], None]})
    weights = KnowledgeWeights(entries=2)
    weights.process({"train": frame})

    assert weights.weights == [2.0, 0.5]
    assert weights.counts == {0: 1, 1: 2}

    with pytest.raises(ValueError, match="entries \\[2\\] are linked by no example"):
        link_weights([[0], [1]], entries=3)
    with pytest.raises(KeyError, match="no `knowledge` column"):
        KnowledgeWeights(entries=2).process({"train": pd.DataFrame({"label": [0]})})


def test_the_union_logits_agree_with_the_union_mask():
    """Both logits of a word come from the open pair that most wants to keep it.

    A maximum per class mixed pairs: one pair keeping a word at `[1, 2]` and
    another dropping it at `[5, -5]` gave `[5, 2]`, which reads as a drop of
    a word the union keeps, and a supervised loss on it moved the second pair.
    A closed pair takes no part, and an example with every gate closed drops
    every word.
    """
    from pyhighlights.components.models.spp.grounded import union_logits

    pairs = th.tensor([[[[1.0, 2.0]], [[5.0, -5.0]]]], requires_grad=True)
    union = union_logits(pairs, th.ones(1, 2))
    assert union.tolist() == [[[1.0, 2.0]]]

    th.nn.functional.cross_entropy(union.view(-1, 2), th.tensor([1])).backward()
    assert pairs.grad[0, 1].abs().sum() == 0

    shut = union_logits(pairs.detach(), th.tensor([[0.0, 1.0]]))
    assert shut.argmax(dim=-1).tolist() == [[0]]
    assert union_logits(pairs.detach(), th.zeros(1, 2)).argmax(dim=-1).tolist() == [[0]]

    random = th.randn(3, 4, 5, 2)
    gate = (th.rand(3, 4) > 0.5).float()
    kept = (random.argmax(dim=-1) * gate.unsqueeze(-1)).amax(dim=1)
    assert th.equal(union_logits(random, gate).argmax(dim=-1), kept)


def test_shared_noise_keeps_each_pair_and_caps_the_union_at_the_likeliest():
    """One draw per word: nested pairs, and a union as likely as its best pair.

    Margins -1, 0.5 and -3 keep a word with probabilities 0.27, 0.62 and 0.05.
    Independent draws keep it in the union with 1 - 0.73 * 0.38 * 0.95 = 0.74,
    and a shared draw with the largest, 0.62.
    """
    margins = th.tensor([-1.0, 0.5, -3.0])
    logits = th.zeros(20000, 3, 1, 2)
    logits[..., 1] = margins.view(1, 3, 1)
    union = {}
    for shared in (True, False):
        model = grounded(shared_pair_noise=shared)
        model.train()
        kept = model.pair_activation(logits)
        union[shared] = float(kept.amax(dim=1).mean())
        assert kept.mean(dim=(0, 2)) == pytest.approx(th.sigmoid(margins), abs=0.02)
        if shared:
            # A pair keeps the word only if every pair with a larger margin does.
            assert th.all(kept[:, 0] <= kept[:, 1])
            assert th.all(kept[:, 2] <= kept[:, 0])

    assert union[True] == pytest.approx(float(th.sigmoid(margins.max())), abs=0.02)
    assert union[False] == pytest.approx(
        1 - float(th.prod(1 - th.sigmoid(margins))), abs=0.02
    )


def test_a_grounded_model_selects_as_the_model_it_extends():
    """FR with a knowledge base: the two choices FR makes, the grounded model makes."""
    from pyhighlights.configurations.fr import GRUFRConfig
    from pyhighlights.configurations.grounded import GRUGroundedConfig

    fr, grounded_model = GRUFRConfig.default(), GRUGroundedConfig.default()
    for field in ("sample_at_evaluation", "repair_empty_selections"):
        assert getattr(grounded_model, field) == getattr(fr, field), field


def test_the_links_reach_the_selection_through_the_comparer():
    """The knowledge loss alone moves the selector, not only the comparer.

    The comparer reads each highlight through the masked pass, which scales
    every word's embedding by its selection. A maximum over the selector's
    states under a boolean mask passed no gradient to the selection, so the
    gold links never shaped which words a pair kept.
    """
    from pyhighlights.utility.losses import compute_losses

    model = grounded()
    data = batch()
    model.train()
    knowledge = [loss for loss in model.losses if loss.name == "knowledge"]

    output = next(model(data).unbind(dim=1))
    loss, _ = compute_losses(knowledge, model.namespace(data, output))
    loss.backward()

    gradients = [p.grad for p in model.selectors[0].parameters()]
    assert all(g is not None for g in gradients)
