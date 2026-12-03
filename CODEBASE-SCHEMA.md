# Codebase schema

## pyhighlights/components/models/spp/genspp.py

The module depends on `pyhighlights.components.models`, `pyhighlights.components.models.spp.base`, `pyhighlights.utility.diagnostics`, `cinnamon.registry`, and `torch`.
`pyhighlights.components.tasks` calls `GenSPPTrainer.fit` from `GenSPPTask.train`.

`GenSPP` extends `SPP` and overrides `select`, `generator_parameters`, `predictor_parameters`, `on_train_epoch_start`, and `configure_optimizers`.

`GenSPPTrainer.fit` calls `_fit`.
`_fit` calls `_Rows.of`, `_candidate`, `_count_threshold_genes`, `_open_pool`, `_search`, and `_close_pool`.
`_Rows.of` depends on `torch.utils.data.DataLoader` and calls the loader's `collate_fn` once over the whole training split.
`_search` calls `_founder_chromosome`, `_score`, and `_run_generation`.
`_run_generation` calls `_crossover`, `_mutate`, `_score`, and `_select_survivors`.

`_score` calls `_evaluate_individual` directly for one device or under diagnostics.
It calls `_evaluate_individual` through a thread pool for CUDA devices, and through `_score_in_worker` in the process pool for several CPU devices.
It then calls `_restored` for each new best candidate.
`_open_pool` creates the process pool with `_start_worker` as initializer and submits `_worker_ready` once per device.
`_score_in_worker` calls `_evaluate_individual` and `_trained_state` on the trainer that `_start_worker` installed.
Work items, results, and initializer data cross the process boundary as `pickle` bytes.

`_evaluate_individual` calls `_candidate`, `_train_predictor`, `_evaluate`, `compute_fitness`, and `_chromosome`.
`_train_predictor` calls `_Rows.batches` once per epoch.
`_candidate` calls `Registry.from_key`, `SPP.load_embeddings`, and `_align_initial_state`.
`_align_initial_state` calls `_generator_names`.
`_restored` calls `_candidate`.

## pyhighlights/components/codes.py

The module depends on `pyhighlights.components.analyzers`, `cinnamon.registry`, `lightning`, `pandas`, and `torch`.
`SelectionCodeAnalyzer` extends `PredictionAnalyzer`; its `analyze` calls `summarize`, its `codes` calls `codes`, its `probes` calls `mask_probes`, its `kept` calls `kept_by_label`, and its `entropy` calls `selection_entropy`.
Its `evaluated` calls `checkpoints`, `_check_corpus`, and `evaluator_readings`.
`checkpoints` calls `replayed` and rebuilds a trained run's task with `Registry.from_key`, then calls its `splits`, `loaders`, and `build_model`.
`replay_predictions` calls `checkpoints`, seeds each seed with `lightning.seed_everything`, and scores it with `lightning.Trainer.test`.
`evaluator_readings` calls the evaluator's `selection_valid` and `predict`.

`selection_entropy` calls `_entropy`.
`mask_probes` calls `mask_features`, `_probeable` and `_probe`, which depends on `scikit-learn` from the `analysis` extra.
`summarize` calls `_rivals`, `complete`, `complete_in_order`, `gold_recall`, `_highlight_scores`, `_where`, `codes`, and `_mean`.
`_rivals` calls `class_highlights`.
`complete` calls `runs` and `contains`.
`complete_in_order` calls `contains`.

## pyhighlights/components/models/spp/evalx.py

The module depends on `pyhighlights.components.models.spp.base` and `torch`.
`EvalX` extends `SPP` and overrides `select`, which calls `RandomSelector.sample` instead of encoding.
Prediction goes through the inherited `SPP.predict`.
`pyhighlights/configurations/evalx.py` registers `RandomSelector`, `EvalX`, and the toy evaluator task.
`pyhighlights.components.codes.evaluator_readings` reads selections with a trained `EvalX`.

## pyhighlights/components/models/spp/grat.py

The module depends on `pyhighlights.components.models`, `pyhighlights.components.models.spp.base`, `pyhighlights.components.models.spp.implementations`, `pyhighlights.utility.diagnostics`, `pyhighlights.utility.losses`, `cinnamon.registry`, and `torch`.
`GRAT` extends `SPP` and builds a `GRATGuider` with `Registry.from_key`.
`GRAT.load_embeddings` calls `SPP.load_embeddings` and then `GRATGuider.load_embeddings`.
`GRAT.__init__` calls `GRAT.share_layer_norm` when `share_layer_norm` is set, and `GRAT.configure_optimizers` and `GRAT.training_step` call `GRAT.rationalizer_parameters`, which calls `SPP.generator_parameters` and `SPP.predictor_parameters`.
`AttentionGuider` extends `GRATGuider`; its `forward` calls `SPPBackbone.encode` and `masked_softmax`, and its `load_embeddings` calls `SPPBackbone.load_embeddings`.
`GuidanceGuider` extends `GRATGuider` and builds a `GRUBackbone`; its `forward` calls `GRUBackbone.encode` and `masked_softmax`, and its `load_embeddings` calls `GRUBackbone.load_embeddings`.
`pyhighlights/configurations/grat.py` registers `GuidanceGuider` under `GUIDANCE_GUIDER`, the default guider of `GRUGRATConfig`.
`pyhighlights.components.tasks` calls `GRAT.load_embeddings` from `SPPTask.build_model`.

## pyhighlights/components/models/spp/grounded.py

The module depends on `pyhighlights.components.models.base`, `pyhighlights.components.models.spp.base`, `pyhighlights.components.models.spp.data`, `pyhighlights.components.models.spp.implementations`, `cinnamon.registry`, and `torch`.
`GroundedSPP` extends `SPP`, builds an `SPPComparer` with `Registry.from_key`, and has no `SPP.predictor`.
`GroundedSPP.forward` calls `GroundedSPP.pairs`, `bag_logits`, and `union_logits`.
`GroundedSPP.pairs` calls `GroundedSPP.entry_states`, `SPPBackbone.encode`, `SPPBackbone.pool`, `GroundedSPP.pair_activation`, `SPP.repair_empty`, and `GroundedSPP.link`.
`GroundedSPP.link` calls `repeated`, `GroundedSPP.read`, `SPP.select_activation`, `SPP.repair_empty`, and `SPPComparer.forward`.
`GroundedSPP.read` calls `SPP.predict` with an identity predictor.
`GroundedSPP.faithfulness` calls `GroundedSPP.entry_states`, `GroundedSPP.link`, `bag_logits`, and `probability`.
`pyhighlights/configurations/grounded.py` registers `EntailmentComparer` and `GroundedSPP`, whose losses include `PAIR_SPARSITY_LOSS` and `PAIR_CONTIGUITY_LOSS` from `pyhighlights/configurations/losses.py`.
`pyhighlights.components.tasks` calls `GroundedSPP.load_knowledge` from `SPPTask.build_model`.

## pyhighlights/components/benchmarks.py

The module depends on `pyhighlights.components.tasks` and `cinnamon.registry`.
`Benchmark.run` calls `Benchmark.resolve`, then builds each resolved key with `Registry.from_key` and calls the task's `run`.
`Benchmark.run` calls `Benchmark.report` and `Benchmark.serialize` after every task.
`Benchmark.resolve` calls `Registry.retrieve_keys` with the name, namespace, tag, and variant filters.
`pyhighlights/configurations/benchmarks.py` registers `ToyBenchmarkConfig` under `TOY_BENCHMARK`, which selects `TOY_TASK` by its `spp` and `toy` tags.

## pyhighlights/utility/spaces.py

The module depends on `cinnamon.configuration` and `cinnamon.registry` only.
`token_spaces` calls `Registry.retrieve_configuration` for each key it meets and calls itself on every dependency of a configuration.
`SPPShapeConfig.default` in `pyhighlights/configurations/base.py` calls `token_spaces` from its `one_token_space` condition.
`SPPTask.__init__` in `pyhighlights/components/tasks.py` calls `token_spaces` on its model key and keeps the single card as `pretrained_model_card`, which `SPPTask.tokenizer` reads.
`pretrained` in `pyhighlights/configurations/tasks.py` calls `token_spaces`, and `TaskConfig.default` calls `pretrained` from its `one_embedding_source` condition.

## pyhighlights/constants.py

The module imports nothing.
It holds the R2A, HateXplain, and ERASER sources and digests, `PRIORITY`, and `PREDICTIONS`.
`pyhighlights/components/loaders.py`, `pyhighlights/components/preprocessors.py`, and `pyhighlights/components/analyzers.py` import these values and re-export them under their previous names.
`pyhighlights/configurations/datasets.py`, `pyhighlights/configurations/preprocessors.py`, and `pyhighlights/configurations/benchmarks.py` read their defaults from it, and `tools/build_datasets.py` reads `PRIORITY` and `R2A_SHA256` from it.

## pyhighlights/configurations

The configuration modules depend on `cinnamon`, `pyhighlights.configurations.keys`, `pyhighlights.constants`, and `pyhighlights.utility.spaces` at run time.
They name the type of a key field as a dotted string, such as `RegistrationKey["pyhighlights.utility.losses.Loss"]`, and import the module of that type under `TYPE_CHECKING` only.
`Registry.build` therefore imports no component module, and `test_the_registry_builds_without_a_component_library` in `tests/test_configurations.py` checks that torch, Lightning, torchmetrics, and transformers stay unimported.
