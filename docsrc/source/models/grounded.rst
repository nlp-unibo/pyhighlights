GroundedSPP: select-then-predict over a knowledge base
======================================================

``GroundedSPP`` is a select-then-predict model for corpora that explain their labels with free text rather than with spans.
Its motivating corpus is ToS-100, from Ruggeri, Lagioia, Lippi and Torroni, 2022, *Detecting and explaining unfairness in consumer contracts through memory networks*, Artificial Intelligence and Law 30(1), 59-92, https://doi.org/10.1007/s10506-021-09288-2.
That corpus records which legal rationales make a clause unfair, and it does not record which words carry them.

Problem
-------

A span annotation says which words of an input explain its label.
A knowledge base annotation says which entries of a fixed set of texts explain it.
The entries form the knowledge base ``K = {k_1, ..., k_M}``, which is a property of the corpus and is shared by every example.
A model grounded in such a base has to answer which entries an input instantiates, and it has to keep the select-then-predict guarantee: whatever decides reads only the highlight.

Method
------

For every pair of an input ``x`` and an entry ``k_i``, the model extracts a highlight pair.
The input-side highlight ``h_i`` holds the words of ``x`` that match ``k_i``.
The entry-side highlight holds the words of ``k_i`` that match what ``h_i`` kept.

One selector serves both sides.
It reads the input's word states concatenated with the pooled state of the entry.
It then reads the entry's word states concatenated with the reading of ``h_i``.
The reading of ``h_i`` is the predictor backbone's masked pass over ``h_i`` alone.
The selector is therefore built at twice the backbone's output width.
The predictor backbone must have the selector backbone's width.

A comparer scores each pair from the masked readings of its two highlights.
A word that ``h_i`` did not keep reaches neither the comparer nor the entry-side selection.
The registered comparer, ``EntailmentComparer``, is an MLP over ``[u; v; u - v; u * v]``.
The ``u - v`` term makes the score directed, because an input instantiates an entry rather than resembling it.

The comparer's two logits give a link margin ``m_i`` for each entry.
The gate names the entry when ``m_i > 0``, and the named entries form ``K_x``.
The gate is a threshold, not a sample, and it is not repaired when it comes out empty.

The model has no class head.
Its positive logit is ``max_i m_i`` and its negative logit is zero.
The example is therefore positive exactly when ``K_x`` is not empty.
A negative example names no entry, and its reported highlight is empty.
A positive example reports the union of the input-side highlights of ``K_x``.
The model supports binary tasks only, with the positive class at index 1.

The maximum is chosen over a noisy-OR, ``1 - prod(1 - p_i)``.
A noisy-OR approaches one as ``M`` grows.
It could call an example positive while every gate is closed.

The input-side selections share their Gumbel noise.
One draw per word of the input serves all ``M`` pairs.
Each pair keeps a word with its own probability ``p_i``, and the union keeps it with the largest of them.
With one draw per pair, the union would keep a word with probability ``1 - prod(1 - p_i)``, which approaches one as ``M`` grows.

On ToS-142 with 28 entries, independent draws made the union keep every word at initialisation.
The sparsity penalty on the union then drove every pair to keep no word.
``shared_pair_noise=False`` restores one draw per pair.
The entry-side selections keep their own draws.

Training
--------

One optimizer takes one step per batch.
The batch and the knowledge base are encoded once each per step by the selector backbone.
The comparer reads every pair through the predictor backbone, which takes ``2 * B * M`` masked passes per step.
The conditioned states are materialised as a ``[B, M, T, 2D]`` tensor, which takes ``B * M * T * 2D * 4`` bytes in float32.

The registered configurations carry four losses.
The classification loss scores the label that ``K_x`` gives.
The two readability penalties read ``pair_union_mask``, the union of every pair's input-side highlight.
Every ``h_i`` is a subset of that union, so the penalties bound each pair, including the pairs of closed entries.

The knowledge loss scores the comparer's logits against the gold links of each example.
Without it, the comparer learns from the classification alone, and the links it names are latent.
A knowledge sparsity loss is registered and left out of the default list, because its target depends on the corpus.

Faithfulness
------------

Sufficiency and comprehensiveness follow :mod:`pyhighlights.components.faithfulness`.
The model decides through its links, so both reference passes score the links again.
For ``p(y_hat | x)``, every ``h_i`` is replaced by the whole input.
For the complement, every ``h_i`` is replaced by what it left out.
The entry-side highlights are selected again in both passes, because they depend on ``h_i``.

No rationale-level term is reported.
The label is positive exactly when ``K_x`` is not empty.
Restricting the base to ``K_x`` therefore keeps the decision.
Restricting it to ``K \ K_x`` keeps only closed entries, which give the negative class.
Both terms would measure this construction rather than the model.

Implementation
--------------

The corpus loader provides the knowledge base through ``HighlightLoader.knowledge``, with the entries in the order the annotation indexes them.
The task tokenizes the base once with the corpus tokenizer and hands it to ``GroundedSPP.load_knowledge``.
The base is neither a buffer nor a parameter, so a checkpoint does not carry a copy of the corpus.
It moves to the module's device the first time the model reads it.

``GroundedSPP.forward`` returns a ``GroundedSPPOutput``.
It carries every field of an ``SPPOutput`` and adds the comparer's logits, the gate, the per-entry score, and the input-side and entry-side highlight of every pair.
It also carries ``pair_union_mask``, the union of every pair's input-side highlight, which the readability penalties read.

Configuration
-------------

Two keys, one per backbone.

The grounded model is FR with a knowledge base, and it makes FR's two choices.
It samples the selection at evaluation, and it does not repair an empty selection.
Its ``predictor`` is ``None``, because the comparer decides.

.. code-block:: python

   from pyhighlights.configurations.keys import GRU_GROUNDED, TRANSFORMER_GROUNDED

A corpus without a knowledge base cannot run these keys, since ``GroundedSPP.knowledge`` refuses to read a base that was never loaded.
A link metric has to be registered with the number of entries in the base, because ``torchmetrics`` needs that number when the metric is built.
