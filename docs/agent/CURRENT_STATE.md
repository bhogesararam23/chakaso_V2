# Current state

Last updated: 2026-12-25 (v2 native core; the block below it is v1's last update of 2026-11-04, the campaign's continuation after the evidence-and-decision phase), after K-031's sampled drift
re-scan, the closure of K-034 and K-035 with [E2635](../../experiments/E2635/record.md)'s measured **D-b**, and the
preregistration of [E2636](../../experiments/E2636/record.md). The
blocks below are dated and kept as the context each result was read in; this first block is the newest.

**Update, 2026-12-25 (sixth pass): roadmap, and E2637.** Work now follows [`../v2/ROADMAP.md`](../v2/ROADMAP.md)
and [`../v2/TECH_STACK.md`](../v2/TECH_STACK.md) (ADR-0060). R1 is done. R2, [E2637](../../experiments/E2637/record.md),
is preregistered and running; read its results with `scripts/read_e2637.py`. The 1.0.0 corpus can no longer be
rebuilt from upstream (K-031).

**Update, 2026-12-25 (fifth pass): research.** [`../research/open-models-2026-12/`](../research/open-models-2026-12/README.md)
surveys the late-2026 open models and proposes experiments (grouped-query attention first, then Muon). Nothing was
built or measured.

**Update, 2026-12-25 (fourth pass): bf16 on AMX.** Implemented and measured: opt-in bf16 matrix multiplies on Intel AMX
([ADR-0059](../decisions/ADR-0059-opt-in-bf16-matrix-multiplies-on-amx.md)). Float32 remains the default and the
parity bar. The training comparison is one seed and is not an experiment record.

**Update, 2026-12-25 (third pass): documentation.** The front page is now the v2 README (v1's is kept as
`README-v1.md`). Charts and terminal recordings are generated from committed data and real runs
([`../assets/README.md`](../assets/README.md)). No capability changed.

**Update, 2026-12-25 (second pass) — hardware targets.** Nothing here is a capability claim.

* **Implemented:** runtime GEMM dispatch (AVX-512 / AVX2 / baseline, each tested), `chakaso-rs hw`, the device
  catalog `configs/hardware/devices.json` and the roofline planner ([ADR-0058](../decisions/ADR-0058-runtime-cpu-dispatch-and-the-accelerator-backend-seam.md),
  [`../v2/hardware-targets.md`](../v2/hardware-targets.md)).
* **Planned, none started:** AMX-BF16 (this host has AMX), AVX512-BF16, SVE2/I8MM, CUDA and HIP backends. Research:
  Metal/MLX, TPU via JAX.

**Update, 2026-12-25 — v2: a native core, checked against v1.** Nothing here is a capability claim; K-001 stands
unchanged.

* **Implemented:** `native/` — C++17 kernels behind a C ABI and Rust crates for the tokenizer, the decoder (forward and a
  hand-written backward), AdamW and the schedules, packing, the training loop with resume, a paged float32/int8 KV
  cache with grouped-query attention, cached generation with v1's sampling semantics, safetensors model directories,
  the `chakaso-rs` binary and the `chakaso_native` extension ([ADR-0054](../decisions/ADR-0054-native-core-rust-and-cpp.md)
  to [ADR-0057](../decisions/ADR-0057-what-stays-in-python.md)). `src/chakaso/native.py` is the Python seam.
* **Verified against v1's own classes** ([`../v2/PORTING.md`](../v2/PORTING.md)): loss to 1e-6 and every gradient to
  1.7e-6 from identical weights; a 40-token seeded continuation identical; tokenizer encoding and fitting identical.
* **Measured, on one 4-vCPU AVX-512 host** ([`../v2/PERFORMANCE.md`](../v2/PERFORMANCE.md)): tokenizer 7–12x faster than
  v1, cached decoding faster than PyTorch, training 0.55–0.78x of PyTorch + oneDNN.
* **Run, not measured:** one native training run on this repository's own Markdown
  ([`../v2/first-native-run.md`](../v2/first-native-run.md)). It is a smoke run with no record written before it, so it
  is not an experiment result and is not counted in the census below.
* **Read back green from the runner:** the `native` CI job (build, test, v1 parity, conversion) and every v1 job,
  run [`51675020358`](https://github.com/bhogesararam23/chakaso_V2/actions/runs/51675020358) at `db09915`.
* **Not done:** batched multi-sequence decode, bf16/int8 weights, prefix sharing, and
  a matched measurement of grouped-query attention's loss cost.

**Update, 2026-11-04 (continued) — a pinned corpus's URLs were re-measured, and the first budget question was
preregistered.** Nothing here is a capability claim; K-001 stands unchanged.

* **K-031's drift re-scan, measured as a sample.** [`scripts/rescan_pinned_sources.py`](../../scripts/rescan_pinned_sources.py)
  ranks each register's sources by `sha256("rescan|" + slug)` and takes four, so the 20-URL sample is fixed by the
  catalogue before a request is made and cannot be chosen after seeing what moved; every request carries the declared
  limits (https only, 20 s, ≤3 redirects, 8 MiB, 2 s apart) and nothing is written outside a temporary directory.
  Measured at 14:18Z on 2026-11-04: **20 of 430 sources, 8,968,096 bytes, all 20 still serving their pinned digest**,
  catalogue file digest `c2c9ee68eb39f730…` unchanged across the run. The rule's blindness is the finding: the sample did
  not contain the one source already known to have drifted, so `science-pg3489` was re-fetched by name and still differs
  at the raw digest while its ingested text stays **identical** — E2615's 2026-11-02 reading reproduced from the other
  direction. Both reports are committed:
  [`../data/gutenberg-multiregister-v1-rescan-2026-11-04.json`](../data/gutenberg-multiregister-v1-rescan-2026-11-04.json)
  and
  [`../data/gutenberg-multiregister-v1-rescan-science-pg3489-2026-11-04.json`](../data/gutenberg-multiregister-v1-rescan-science-pg3489-2026-11-04.json).
  Twenty clean URLs bound nothing about the
  other 410, drift is judged by content digest because the fetcher returns no response headers, and a refused fetch is
  its own status and never an "unchanged". **Still open, and the owner's:** where an archive is kept — five candidate
  hosts with their trade-offs against the measured 59,220,202 bytes and the 3.5-second verification are in
  [artifact policy](../internal/engineering/artifact-policy.md), and the four choices that belong to the owner are named
  as theirs rather than decided here.
* **E2636 preregistered, and no arm has run.** [experiments/E2636/record.md](../../experiments/E2636/record.md) asks the
  one budget question every measured arm left open by stopping at it — E2607, E2608, E2611 and E2630 all report
  `completion: budget_ceiling` with validation still falling, so no validation minimum has ever been observed for a
  trained model here. Three same-host pairs at seeds 7, 13, 17; `max_steps` 2,400 against 7,200 and nothing else
  ([`configs/experiments/E2636-adopted-budget-2400.toml`](../../configs/experiments/E2636-adopted-budget-2400.toml) is
  E2625's plan verbatim, and a test holds it to that); the adopted rule named in both files as
  `SPACE_PREFIXED_PRE_TOKENIZER`; the verdict band derived from E2630's measured σ(O1) 0.001595 by E2614's
  1.96·√2·σ rule (0.004418, rounded to **0.005**) with the inherited **0.02** printed beside it rather than retired. Cost
  is arithmetic on measured clocks — **9.8–11.4 hours** single-process on this host — which is why it is preregistered
  for a separately approved session and not scheduled here. **Status: preregistered. No number in it is a result.**
* **The reading that record will need, implemented and tested now**
  ([`scripts/read_budget_extension.py`](../../scripts/read_budget_extension.py), 32 tests). A budget comparison cannot go
  through `chakaso.training.arm_comparison`, whose `_MATCHED` table deliberately refuses arms with different update
  counts — for every other record that difference is a protocol change. So the record carries its own guard: corpus,
  split, tokenizer, architecture, parameter count, seed, the whole optimizer recipe, the packed pool, both evaluation
  caps and the `evaluation_sample` block must agree, the ratio must be the declared 3×, both arms must have finished at
  their own ceiling, and a report whose `best_step` disagrees with the validation argmin computed from its curve is
  refused. It reports where each long curve bottoms out, how fast its final quarter is still moving, and the paired
  difference against both bands, and it prints a letter only when handed
  [`configs/analyses/budget-extension-e2636-v1.json`](../../configs/analyses/budget-extension-e2636-v1.json) — the ADR-0052
  contract, with the declaration loaded against the tool's own fact names so a typo cannot become a condition that never
  fires. **Implemented and tested; not yet used on any measurement.**
* **What the audit of the tree found, recorded because it is the kind of thing that hides.** `main` was **red on the
  runner** at `1fd9f06`: that commit landed a 97-character `pytest.raises` line, and the `Format` step in each of the
  three core jobs refuses it, while the train and model-path tiers do not run that step — so a partial-looking failure
  was a whole-tree one. Fixed forward in `e62f8fe`, not amended, and CI read back green at that head (run 41852523571).
  E2635's **D-b** was independently re-executed for this session: `scripts/clustered_probe_verdicts.py` over the same
  committed probes at the same seed reproduced [`context-clustered.json`](../../experiments/E2635/context-clustered.json)
  **byte for byte** (`a7df2d04aeb1ef06…`), which is what "reproducible from its committed evidence" has to mean.


**Update, 2026-11-03/04 — what exists now that did not.** Nothing here is a capability claim; K-001 stands unchanged.

* **Four measured records, each preregistered before its run and each with its evidence committed beside it.**
  [E2630](../../experiments/E2630/record.md) (**Y2-a** — the space-prefixed tokenizer at E2614's own five seeds on this
  host: Δ(O1) +0.026431 with a 95 % Student-*t* interval of [+0.023212, +0.029650], every draw positive, and the
  treatment's own seed deviation *smaller* than the control's, 0.001595 against 0.002240).
  [E2631](../../experiments/E2631/record.md) (**N-b** — the vector weight-decay exemption measured against E2626 seed 7:
  Δ(O1) −0.003499 against a 0.0062 tie margin, Δ(whole pack) −0.003606 against 0.00933, nothing measurable, the option
  stays off by default on a measurement).
  [E2632](../../experiments/E2632/record.md) (**R-a** — the refit-sensitivity half of the tokenizer question: four
  ~4.01M-character fitting samples × two pre-tokenizer rules, eight distinct vocabularies, within-sample compression
  ratios 1.405175/1.409317/1.409002/1.405079, relative spread 0.30 %, so the advantage is the rule's and not one merge
  history's — and a 12M fit beats a 4M fit by nothing at 4,096 identifiers, which is saturation at the identifier
  count). [E2633](../../experiments/E2633/record.md) (**L-a** — the first *test* on held-out loss rather than a
  threshold beside it: four published whole-pack numbers reproduced to better than 1e-9, both material arm pairs
  separated by a work-clustered interval, the inside-the-band pair left alone, and one held-out book carrying a third
  of the mixture's 0.108-bit headline effect).
* **The probe-vs-arms question, bounded by a measurement** ([E2634](../../experiments/E2634/record.md), **G-a with its
  qualification**): the continuation instruments were enlarged to **745 items** — the most the corpus's held-out works
  support, after the builder refused 220 science passages and yielded 172 — and one reading, `context_pmi_permuted`,
  separates both material arm pairs under Holm (p = 0.013718 and 0.003658) with its discordant items spread over 24 and
  26 of the pack's works. Its untrained floor is **0.3812**, the reading E2627 refused to use because a permuted span is
  disfavoured by a random network for reasons that are not linguistic. Among the readings whose floor is at chance the
  best p moved from 0.049 to **0.031539** against a first Holm step of 0.016667, about the √n scaling theory allows and
  still a factor of two short: separating `prior_span` at this discordance rate needs ~1,700–2,000 items and the works
  will not supply them. **No capability claim** — the finding is a bound on what a probe can resolve between two
  independently trained models, and E2629's Z-d now has a measured reason attached to it.
* **Evidence that survives being committed** ([`chakaso.training.outcome_vectors`](../../src/chakaso/training/outcome_vectors.py),
  K-032 closed): a probe's per-item verdicts are stored as one bit per item plus one shared item listing, with the
  SHA-256 of the array they replaced, so `restore_probe_result` rebuilds it and refuses if the digest differs. E2626's
  and E2627's probes re-extract at 127 KB, 87 KB and 240 KB from 1.45 MB, 1.55 MB and 2.28 MB, and E2629's refused
  reading was re-run from those bytes to produce all eight instrument rows identical to its published `results.json`.
* **A run states its sample** ([`chakaso.training.packing`](../../src/chakaso/training/packing.py), K-033 closed):
  `target_segments` states the seam rule once and `sample_composition` counts documents, works and scored positions per
  register from the pack's own identifiers, with an explicit zero row for every register the cap never reached. The
  report's top-level `evaluation_sample` block is deliberately outside `protocol_digest`, so stating it cannot make a
  future run incomparable with the thirty measured ones.
* **The raw bytes a pinned corpus was downloaded from** ([`chakaso.training.corpus_archive`](../../src/chakaso/training/corpus_archive.py),
  K-031's mechanism): one deterministic `tar.gz` whose digest is a function of its contents alone, a build that refuses
  a file whose bytes no longer match its catalogue, a verify that re-hashes every member rather than trusting a
  manifest, and `chakaso corpus archive|verify-archive|extract-archive`. Built and checked on the real 430-source
  multiregister corpus: two builds of the same tree digest identically, 24 s to build, 3.5 s to verify. **Where the
  archive is kept, and the 430-URL drift re-scan, are still open.**
* **Paired statistics** ([`chakaso.training.paired_stats`](../../src/chakaso/training/paired_stats.py)): a Student-*t*
  quantile from the regularised incomplete beta (verified against nine published values), a mean confidence interval,
  and an exact sign test on the rarer sign — the three that E2630's interval and E2631/E2633's readings needed and the
  repository did not have.
* **The space-prefixed tokenizer is adopted, and nothing inherits a rule** ([ADR-0051](../decisions/ADR-0051-the-space-prefixed-pre-tokenizer-is-adopted-and-a-run-stops-inheriting-one.md)):
  `DEFAULT_PRE_TOKENIZER` becomes the space-prefixed rule; `LEGACY_DEFAULT_PRE_TOKENIZER` is what an artifact that names
  no rule means, pinned by a test to its literal value because the checkpoint format reads that constant when the key is
  absent — without it, moving the default would silently re-tokenise every released artifact; and `load_plan` refuses a
  protocol that fits a vocabulary without declaring `tokenizer_pre_tokenizer`. Eleven test fixtures that had been relying
  on the ambient default now name the rule they mean.
* **Two documentation gates** ([`tests/test_repository_hygiene.py`](../../tests/test_repository_hygiene.py)): a numeric
  census count in an owner document is checked against the directories and against the parser's own command list
  (K-013's mechanism), and a record whose `## Results` section exists while its status still says *preregistered*
  fails. Both were written after this session produced three stale counts and three stale statuses by hand.

**Update, 2026-11-02 (third session) — what exists now that did not.** Nothing here is a capability claim.

* **Checkpoint format, additive only** ([ADR-0046](../decisions/ADR-0046-checkpoint-records-the-tokenizer-frequency-floor-as-an-optional-field.md),
  [ADR-0048](../decisions/ADR-0048-the-pre-tokenizer-is-a-named-part-of-a-vocabulary-s-identity.md)): an optional `tokenizer_min_frequency` and an optional
  `tokenizer_pre_tokenizer`, each written only when known / non-default, no schema bump. Old artifacts, `chakaso-base@0.1.0` included, verify and re-save byte for byte and report the floor as *unrecorded*.
* **Tokenizer**: a vocabulary names its pre-tokenizer from a small registry; a **space-prefixed** rule exists (opt-in, used by nothing yet) so H17 can be tested. 34–39 % of the committed vocabulary's identifiers are whitespace (measured,
  `scripts/measure_token_classes.py`).
* **Corpus catalogue** ([ADR-0047](../decisions/ADR-0047-a-pinned-corpus-declares-the-digest-of-the-text-it-ingests.md)): a source may declare `ingested_sha256`; `ingest` refuses text that differs; `verify_raw` still refuses every raw mismatch and now says
  whether the ingested text is identical. The multiregister catalogue declares all 430. **Where raw bytes are archived is undecided** (K-031).
* **Experiment plan**: `tokenizer_pre_tokenizer` and `evaluation_selection_tokenizer_file` (the held-out documents chosen by counting with one reference vocabulary, so two tokenizers are scored on the same text — found because identifier-capped
  packs differ across tokenizers). Neither changes a default report or protocol digest.
* **Training engine**: the per-update batch plan no longer shuffles the whole example range each step (28 ms → 590 ms per update at 78k → 780k windows, now 1.7 µs; same batches).
* **First capability instrument** ([E2621](../../experiments/E2621/record.md), [E2622](../../experiments/E2622/record.md)): `chakaso.training.minimal_pairs`, `sequence_log_probabilities`, an 800-pair self-written probe in two versions
  (`configs/probes/`), `scripts/evaluate_minimal_pairs.py`. Version 2 is identifier-balanced; across seven untrained initialisations its per-phenomenon floor is within 0.44–0.54 on **three of eight** phenomena, which are the only ones read.
  On those 300 pairs the trained decoders score 0.86–0.95 and the 1,200-update model 0.65 (untrained 0.47–0.51; one seed each). The trained decoder is **at chance on plain subject–verb agreement**. Preference for grammatical sentences, not generation; K-001 stands.
* **Second capability instrument** ([E2623](../../experiments/E2623/record.md)): `chakaso.training.continuation_items`, `continuation_log_probabilities`, `scripts/evaluate_continuations.py`. A held-out probe of whether a model uses the 64-identifier passage it is given, scored by pointwise
  mutual information so a model that ignores its passage sits at exactly one half. Trained decoders score 0.96–0.99 (easy distractor) and 0.92–0.95 (hard); seven untrained initialisations 0.451–0.516. Valid, but near ceiling: it cannot rank the trained arms.
* **Rungs — one run published as many loadable models** ([ADR-0050](../decisions/ADR-0050-a-run-can-write-usable-models-at-declared-points-on-its-curve.md),
  [E2626](../../experiments/E2626/record.md)): `curve_artifact_steps` names evaluation points in the plan, the study writes
  `{experiment}-step{N}-decoder.pt` beside the final checkpoint, and `score_artifacts()` re-scores any such artifact against the plan's own
  corpus and tokenizer, refusing a foreign one. E2626's P4 verified the mechanism costs the run nothing: all 43 tensors of the ladder's
  step-2400 artifact are bit-identical to E2614's seed-7 checkpoint and every shared validation point matches to the last digit. A rung is
  an evaluation point, not an arm, so it cannot rank two independently trained models.
* **Instrument sensitivity** ([E2626](../../experiments/E2626/record.md)): `chakaso.training.paired_stats` (exact McNemar, Spearman ρ with
  average ranks, Holm step-down, sign agreement), `chakaso.training.probe_sensitivity` (`compare_instruments`, verdicts S-a…S-d) and
  `scripts/analyse_probe_sensitivity.py` measure each probe against one training curve ordered by held-out loss. Verdict: **neither
  instrument earns S-a**. The usable minimal-pair subset tracks the curve (ρ 0.951, 63 of 74 material rung pairs separated, down to a
  0.0218-bit gap) but contradicts the loss on one pair (rungs 1600 vs 1800, 24:2 discordant, p 1.0 × 10⁻⁵); the continuation probe tracks it
  (ρ 0.918), separates 23, and after update 400 resolves nothing.
* **Same-region continuation probe, v2** ([E2627](../../experiments/E2627/record.md)): `chakaso.training.context_continuations` and
  `scripts/evaluate_context_continuations.py` rebuild the distractor from the anchor document itself (prior span, next span, permuted,
  reversed) over 215 items whose digest is committed. Three of four kinds sit at chance untrained across seven initialisations
  (0.4638/0.4684/0.4678); `permuted` fails its floor at 0.4425. Only `prior_span` has headroom (endpoint 0.9395) and it is the one kind that
  earns a usable verdict, S-b. **No kind separates any of the ten pairs among five independently trained seeds**, and E2623's v1 number
  reproduced to the last digit (0.986046511627907) — so the ceiling is the span construction at this scale, not the distractor's topic cue.
* **Probe item clusters (K-035, Implemented 2026-11-04)**: `chakaso.training.item_clusters` gives every probe item a
  cluster — the held-out **work** its passage was cut from for the two corpus probes, the **phenomenon** whose template
  it follows for the authored pair probe — and the three `scripts/evaluate_*.py` runners write that pairing into the
  result with a digest of its own, which `scripts/extract_report.py` keeps whole. A clustering claim therefore costs a
  reader nothing: E2634 had to rebuild 745 items from a 149 MB snapshot to say its separations spread over 24 works.
  The item-set digests do not move (the cluster follows from the already-hashed `document`), pinned by tests against
  the values the committed code produced.
* **Work-clustered paired verdict test (Implemented 2026-11-04)**: `chakaso.training.paired_verdicts` is E2633's
  reading ported from loss to binary item outcomes — the paired difference of two arms' per-item verdicts, with a
  **sign-flip randomization p-value over the works** (enumerated exactly up to 16 works, resampled beyond that, seed
  reported), a cluster bootstrap interval on the same difference, a design effect, a leave-one-work-out table, and the
  item-level exact McNemar p beside it labelled as the optimistic reading. With one item per work it reproduces
  McNemar's p to the bit (asserted against `paired_stats.mcnemar_exact`); with every item in one work it reports
  p = 1.0 and no interval, because a single cluster cannot be resampled into a difference. **It changes what
  "separated" means, not what was sampled, and it is not a capability claim** — K-001 is untouched by whatever it
  reports.
* **Work-clustered reading of the committed probes** ([E2635](../../experiments/E2635/record.md), measured
  2026-11-04): `scripts/clustered_probe_verdicts.py` put both readings on E2634's own 745-item rows. Outcome **D-b** —
  of the two separations `context_pmi_permuted` reported, `E2612-T` / `E2612-P` moves from p = 0.013718 (item-level) to
  **p = 0.030985** (clustered over 61 held-out works) and stops being a separation, while `T` / `H` moves 0.003658 →
  0.008996 and stays one; the verdict holds at seeds 11 and 13 with 20,000 draws. Design effects run 0.64–1.64 on the
  corpus probes — and **seven of the eighteen** are below 1.0, so within-work dependence is not uniformly
  variance-inflating. The authored pair probe is the extreme case: 800 pairs in 8 phenomena are worth ~49 independent
  observations, and its trained-versus-random contrast falls from p ≈ 3 × 10⁻³⁵ to 0.0234, above Holm's first step —
  a randomization test over eight clusters cannot report below 0.0078 at any item count. E2634's hand-computed
  clustering (24 and 26 works, `mathematics-pg302` at 11.6 %) reproduced exactly from the digest-gated rebuild, which
  is the K-035 mechanism working. No capability claim: K-001 is untouched by every number in that record.
* **Outcome vocabularies (K-034, Implemented 2026-11-04, [ADR-0052](../decisions/ADR-0052-an-analysis-prints-the-verdict-its-record-declared-or-none-at-all.md))**:
  `chakaso.training.outcome_rules` reads a record's declared letter → condition list, and `compare_instruments`,
  `scripts/analyse_arm_pairs.py` and `scripts/analyse_probe_sensitivity.py` print **no verdict letter they were not
  handed** — `--outcome-vocabulary`, or `--statistics-only` for the facts alone. The `S-a…S-d` constants, E2626's 0.9
  bounds, and E2629's `Z-a…Z-d` moved into `configs/analyses/` as declarations; a vocabulary naming a fact the analysis
  does not compute is refused at load, and facts no rule covers are refused rather than rounded into a catch-all. E2634's
  analysis re-run under its own declaration returns **G-a** with a `pairs` array byte-identical to the `results.json`
  the tool mislabelled `Z-a`, and E2629's returns **Z-d** with all eight verdicts identical.
* **Arm-pair test of the instruments** ([E2629](../../experiments/E2629/record.md)): `scripts/analyse_arm_pairs.py` hands the probes two
  independently trained arms whose loss gap is already committed — E2612's mixture (2.055447 whole-pack bits per character) against its
  prose-only control (2.163693), matched by `chakaso.training.arm_comparison` on corpus, split, vocabulary, seed, budget and denominators —
  plus E2613's half-prose arm (2.168218) as the pair the 0.02 band calls equal. Verdict **Z-d: nothing ranked it.** On its three usable
  phenomena the grammatical probe tied the two arms at 0.89000 and put the worst model on top (0.90000), ρ = −0.866 against the criterion
  (−1.000 across all 800 pairs); both continuation readings ordered all three arms correctly and separated nothing, the closest being
  p = 0.049 against Holm's 0.05/3 = 0.016667 step. All eight instruments left the inside-the-band pair alone. E2626's sensitivity figures are
  therefore upper bounds in the strongest sense available here: between arms the same instrument does not merely resolve less, it inverts.
  K-001 unchanged, and every claim of the form "this arm is better" rests on held-out loss and nothing else measured here.
* **Measured this session**: E2617 (cross-machine repeat of E2614 seed 7: **X-b**, differences ≤ 0.0025 bits per character; the same-host repeat is bit-identical, so the gap is a machine effect), E2621, E2622, E2623. E2618 (five seeds on the 0/25/50 % arms: **H9-a′**, the 25 % arm is lowest on the equal-weight register mean and ordered against both others, by 0.009 and 0.014 bits per character; a candidate working mixture, not a changed default). E2619 (**Q-a**: at fixed updates, four passes over a 5M pool cost held-out prose 0.011–0.015 bits per character; one and two passes tie; prose-only reruns on this host agree with the other host's to within 0.0005). E2620 (**V-a**, one seed: a space-prefixed tokenizer lowers O1 by 0.0264 and the whole pack by 0.0321 bits per character at equal updates and positions, confounded with 40 % more text per update; its vocabulary is committed beside the record). E2624 (equal text, 30 % fewer updates: W-b — the loss is the updates, 0.058 bits per character) and E2625 (equal updates and documents: **X-a**, O1 −0.0229 and whole pack −0.0286, so the gain is the tokenizer's at fixed compute and distinct text; a candidate, no default changed). E2626 (instrument sensitivity against a 13-rung training curve: **no S-a**; the minimal-pair probe tracks it at ρ 0.951 and separates 63/74 material pairs but contradicts the loss on one pair, the continuation probe separates 23 and resolves nothing past update 800). E2627 (same-region continuation probe: **T-a on `prior_span` only**, `permuted` fails its floor, and no kind separates any pair across five trained seeds — v1's ceiling reproduced exactly, so it is the construction, not the distractor). E2628 (H17 at a second seed on the second host: **Y-a**, O1 +0.0294 and whole pack +0.0349 at the control's updates and documents, every register improving, so the tokenizer's gain now rests on two independent initialisations; still no default changed).  E2629 (the two probes asked to rank two independently trained arms: **Z-d**, nothing ranked them — the grammatical probe tied the arms and inverted the ordering, ρ −0.866, while both continuation readings ordered all three arms correctly and separated nothing, closest p 0.049 against Holm's 0.016667; the pair inside the band was left alone). CI was green on all eight jobs. E2618 (five seeds on the 0/25/50 % arms: **H9-a′**, the 25 % arm is lowest on the equal-weight register mean and ordered against both others, by 0.009 and 0.014 bits per character; a candidate working mixture, not a changed default). E2619 (**Q-a**: at fixed updates, four passes over a 5M pool cost held-out prose 0.011–0.015 bits per character; one and two passes tie; prose-only reruns on this host agree with the other host's to within 0.0005). E2620 (**V-a**, one seed: a space-prefixed tokenizer lowers O1 by 0.0264 and the whole pack by 0.0321 bits per character at equal updates and positions, confounded with 40 % more text per update; its vocabulary is committed beside the record). E2624 (equal text, 30 % fewer updates: W-b — the loss is the updates, 0.058 bits per character) and E2625 (equal updates and documents: **X-a**, O1 −0.0229 and whole pack −0.0286, so the gain is the tokenizer's at fixed compute and distinct text; a candidate, no default changed). E2626 (instrument sensitivity against a 13-rung training curve: **no S-a**; the minimal-pair probe tracks it at ρ 0.951 and separates 63/74 material pairs but contradicts the loss on one pair, the continuation probe separates 23 and resolves nothing past update 800). E2627 (same-region continuation probe: **T-a on `prior_span` only**, `permuted` fails its floor, and no kind separates any pair across five trained seeds — v1's ceiling reproduced exactly, so it is the construction, not the distractor). E2628 (H17 at a second seed on the second host: **Y-a**, O1 +0.0294 and whole pack +0.0349 at the control's updates and documents, every register improving, so the tokenizer's gain now rests on two independent initialisations; still no default changed). CI was red on the core and train tiers for six runs after a test lacked an `importorskip`; fixed and read back green.

**Update, later on 2026-11-01 — the campaign's measurement defects are closed, the identity regression they caused is
found and fixed, and the next two experiments are preregistered.** Nothing in this block is a model result.

**Closed this day** (each with a test that fails against the previous code, except where noted): the held-out scorer now
applies document masking when the run trained with it (T5; ADR-0040 amended); a whole-work split reports the duplicates
it excludes (K-025); a run on a foreign corpus is refused the repository's own generation prompts (K-026); a partition
block names its population and scored denominators apart (K-027); a protocol digest a faithful re-run can reproduce is
printed beside the file digest (K-028); a corpus selection pins the catalogue it sampled, and `--verify` replays it
(K-029); a fit that ends short of the declared vocabulary size is refused; JSON vocabulary and character-checkpoint saves
are staged and no longer replace a file unasked; a checkpoint write no longer advances the run's random stream; a run
report states its optimiser recipe. Six latent observations from the audit are filed as K-030: items 1, 2, 5 and 6 are closed (6 on 2026-11-02, ADR-0046), 3 partly, 4 reviewed.

**The fix for K-025 moved an identity, and E2613's first launch found out.** Reporting the three duplicates in E2612's
split changed `UnitSplit.fingerprint`, which keys the tokenizer cache, so the first E2613 launch refitted a different
vocabulary and trained on it for 95 minutes. The fingerprint now covers the side assignment only (E2612's split
reproduces `adf650435c3a9068` from the pinned snapshot), `--expected-tokenizer-fingerprint` makes the mistake a
refusal, and the record carries a dated deviation section. That run is disclosed as **R1**, a differently-conditioned
observation, and decides nothing. The valid arm, with E2612's vocabulary, was running when this was written.

**New inputs and instruments.** E2612's vocabulary is committed as an input
(`experiments/E2612/vocabulary-434debe82f949347.json`, [ADR-0044](../decisions/ADR-0044-a-vocabulary-a-record-cites-is-committed-beside-it.md))
and loaded with `--tokenizer-file`; a study reads its plan from a committed TOML (`--protocol`,
`configs/experiments/`); the seed study aggregates a decoder run with register partitions and reports the interval a
standard deviation from few runs deserves; `compare_arms` rebuilds an arm comparison from reports after proving the arms
matched and reproduces E2612's committed aggregate exactly; `overlap_report` measures near-duplicate leakage between a
split's sides. `scripts/audit_citations.py` checks every arXiv citation against arXiv.

**Measured, besides the above.** On E2612's own split, 0.217 % of held-out 8-word windows also occur in training (0.156 %
at 16 words), no held-out work above 3.0 % — small, not zero
([audit](../internal/engineering/split-leakage-audit-2026-11-01.md)). All 106 distinct arXiv identifiers the
documentation cited resolve and 47 of 47 named first authors are right; 122 of 261 citations could not be checked from
their line, and three defects in two entries were corrected
([audit](../internal/engineering/citation-audit-2026-11-01.md)). The committed English vocabulary encodes four non-Latin
scripts as raw bytes, 1.00 bytes per token ([note](../internal/engineering/multilingual-tokenization-2026-11-01.md)).

**Decided.** [ADR-0043](../decisions/ADR-0043-training-stages-are-separated-by-what-changes-and-entered-by-gates.md)
separates base pretraining, mid-training and post-training by the one thing each changes and states the entry gates, all
closed today except the noise floor, which E2614 measured for the E2612-T configuration only (a coherence instrument and a behaviour evaluation remain unbuilt). [ADR-0044](../decisions/ADR-0044-a-vocabulary-a-record-cites-is-committed-beside-it.md)
commits the one vocabulary no command can refit.

**E2613 and E2614 are measured.** E2613 measured it: with every condition verified matched, a prose-only arm at 10M identifiers scored prose **1.80621** against the mixture arm's 1.83952 (−0.03331, outside the 0.02 band) and the 20M prose arm's 1.80926 (−0.00305, inside it): **H8-b**, decision rule 2, H8 as worded falsified. Caveats the record states: the arm made about twice the mixture's prose passes (so the cost may be positions spent on technical text, not harm from it; the one-pass follow-up is live and unrun), one seed ([E2613](../../experiments/E2613/record.md)). [E2614](../../experiments/E2614/record.md) then measured the noise the band is supposed to clear: **five seeds** of E2612 arm T's configuration (initialisation and data order moving together, one split, truncated budget) give a seed standard deviation of **0.00226** bits per character on prose, **0.00337** on the whole pack and **0.01232** on mathematics. By the rules declared before the run, the 0.02 band is **justified for prose** (R1), **plausible but unproven for the whole pack** (R2: the upper end of the 95 % interval puts a one-seed band at 0.0268) and **replaced by 0.035 for mathematics** (R3). Seed 7 reproduced E2612 arm T with a difference of exactly 0.0 on every metric. Re-read against the spread, E2612's prose cost and technical gain and E2613's H8-b all stand; E2613's remark that mathematics carries the H-against-P gap is withdrawn (+0.06499 is inside the noise of the replacement band). The spread of the prose-only arms and the spread over *which works are held out* are not measured.

---

**E2612 ran both arms on 2026-10-30 and is now recorded.** At a fixed model, tokenizer, split, seed and
20,000,000-identifier budget, training across five registers instead of prose alone lowered held-out bits per
character on the technical aggregate by **0.27584** (13.8× the preregistered 0.02 band; better on all four
technical partitions; the whole mixed test pack by 0.10825) while raising prose by **0.03026** — outside the
no-damage tolerance by 1.5×. That is its declared **decision rule 2: a trade-off**, so ADR-0041's capacity step is
not licensed by it and the data lever is real but not free. Both arms again selected the 2,400-step ceiling with
validation still falling, so every number is a floor. **No capability claim follows**: the arm with the better
loss produced the *more* repetitive samples (`looping_fraction` 0.4 → 0.6), which extends E2610's finding rather
than contradicting it. [E2612](../../experiments/E2612/record.md), with a committed
[`results.json`](../../experiments/E2612/results.json).

**The declared confound is now measured, and it is the next experiment.** The training pool is 50.51 % prose by
characters, so at a shared cap the mixture arm saw roughly **10.1M** prose identifiers against the control's
20.0M. E2612's narrow H2 failure therefore cannot be attributed to the mixture rather than to prose dose, and a
third arm at ~10M prose identifiers alone (H8) is the cheapest open answer in the repository.

**A measured result was not re-trainable, and now is.** The byte-pair merge loop indexed in `6f3274f` discarded a
pair whose count fell as an earlier merge rewrote its shapes, so it no longer chose the pair its docstring names.
Re-fitting E2608's own training side produced `a1ef04f64739cd4b` against the recorded `b597eb34f13d9058`,
diverging at merge rank 5 and encoding that corpus 0.583 % worse. `cfdcd1a` fixes it and reproduces
`b597eb34f13d9058` exactly; two regression tests compare the indexed loop against a brute-force reference of the
documented rule and **both fail against the pre-fix code** — the previous 1,705-test suite passed the behaviour
change because no test stated the rule independently. Residue: exact fitting costs **35.3 minutes** for a
12.7M-character sample (against ~29 s at 4.0M for the wrong loop), and E2612's own vocabulary, fitted by the
defect, is now reproducible only through its git-ignored cache.
[K-024](KNOWN_ISSUES.md), [ledger V-24…V-29](../internal/engineering/research-verification-ledger-2026-11-01.md).

**The 2026-11-01 research campaign is filed, and it changed no architecture.** Two code audits, four primary-source
reviews (eleven frontier mechanisms, five small-model families, the scaling and data foundations, and every
candidate corpus with its licence read at the source), 70 numbered annotations across the research documents, and
a 33-row verification ledger. Index, decision matrix and roadmap:
[`chakaso-research-campaign-2026-11.md`](../research/chakaso-research-campaign-2026-11.md); closing report:
[`research-campaign-report-2026-11-01.md`](../internal/engineering/research-campaign-report-2026-11-01.md); the 2026-11-03
phase — ADR-0049 and ADR-0050, rung artifacts, the paired statistics, and E2626 through E2629 — closes in
[`research-campaign-report-2026-11-03.md`](../internal/engineering/research-campaign-report-2026-11-03.md), and the
2026-11-03/04 evidence-and-decision phase — E2630 through E2634, K-032/K-033/K-030-closed, the raw-byte archive and
ADR-0051's tokenizer adoption — in [`research-campaign-report-2026-11-04.md`](../internal/engineering/research-campaign-report-2026-11-04.md).
The verdict on frontier architecture at this scale is **0 adopt, 1 adapt, 2 test, 8 reject**, on measured grounds:
Llama 2's own Table 1 puts GQA at 70B, Meta states multi-token models "are worse than the baseline for small
model sizes", Gemma 3 dropped Gemma 2's soft-capping a generation later, and Mistral's 4,096-token sliding window
exceeds Chakaso's entire context. Its licensing finding is that a web corpus licenses its **packaging**, not its
text, so the recommended modern source is a CC0 public-domain newspaper corpus rather than a better-known filtered
web dump. Five issues were filed alongside K-024 (K-025 … K-029), three of which make a sentence in tracked text
untrue.

**What the campaign did not find is also state.** It looked for a leak in the measurement comparison machinery and
did not find one: baselines are fitted on training targets only, the tokenizer sample is drawn from the training
side only, snapshots re-hash every document body, artifacts are written atomically and refuse to clobber, and
E2612's arms are equal on ten fields checked individually. **The next unit** was E2613's exposure control (now measured); the next after it was E2614's seed spread (now measured), not a
capacity step; the 0.02 materiality band now has a measured noise floor for the E2612-T configuration, and the next unit is the data lever, H9, judged against it. H9 was preregistered as [E2615](../../experiments/E2615/record.md) (a 0/25/50/75/100 % prose-share sweep; share-composed training sets, ADR-0045) and is now **measured on 2026-11-02 as H9-c, unresolved**: the equal-weight mean is lowest at 25 % prose but 0 %, 25 % and 50 % cannot be told apart, 75 % and 100 % are separably worse, prose improves and every technical register worsens with prose share, and no mixture is named. [E2616](../../experiments/E2616/record.md), E2613's one-pass control, is also measured (R-a, flagged: a halved schedule is a sufficient explanation, so the arm does not separate passes from updates). Both ran on a 4-core host with torch 2.15.0+cpu, not the 14-thread torch 2.13.0 host of E2612–E2614; the previous session's launch of E2615 left nothing and is not used.

---

Previous state, 2026-10-29, after E2611, the open-model research package and ADR-0040/ADR-0041.

**E2611 answered E2608's confound.** A 1,018,240-parameter decoder — the control's width, depth, heads,
feed-forward, vocabulary, context, data, split, seed, batch shape, token budget and schedule, with 1.8% fewer
parameters — reached **1.8077 bits per character** against the 1,037,056-parameter transformer's **1.9043**.
The difference is **0.0966 bits (5.1% relative)**, outside the preregistered ±0.02 band, so about 44% of
E2608's 0.2178-bit gap survives a capacity- and context-matched comparison: that gap was not scale and
context alone. Both arms still selected the 2,400-step ceiling with validation falling, so both numbers are
floors. The small decoder's greedy text is less repetitive than the released 3.4M decoder's (word distinct-1
0.721 against 0.505, human 0.853) and still not usable; no capability claim is made.
[E2611](../../experiments/E2611/record.md).

**The open-model research package** is in [`../research/`](../research/): a sourced DeepSeek/Qwen/OLMo/SmolLM/
TinyLlama comparison, the next training design, a licensed data curriculum, capability benchmarks, a compute
and scaling plan, and an integration contract. [ADR-0041](../decisions/ADR-0041-next-training-target-general-base-with-technical-mixture.md)
takes the consequential decision: the next target is a general base with a technical mixture, and the next
unit is an equal-token **data** experiment, not an architecture change. [K-022](KNOWN_ISSUES.md) files the
reason: the only licensed corpus is 6.72M identifiers in one register, already seen ~4.2 times.

**Document-boundary attention masking** is implemented as an opt-in, decoder-only training option
([ADR-0040](../decisions/ADR-0040-document-boundary-attention-masking.md)): `pack_units` can carry each
position's source document, the decoder can confine attention to it, the default path is byte-identical to
every measured protocol, and the paired masked/unmasked experiment has **not** run.

**The next unit** is the equal-token data experiment at the 3.4M decoder scale (ADR-0041), preceded by corpus
acquisition and whole-work splits; E2609's decoder seed spread is the other open measurement.

## The 2026-10-24 state

After the foundation release (nodes A–R, ADR-0037/0038/0039) and the documentation audit that followed it.
What changed since the release commit is that **E2608 finished and was measured**, and that four numbers in
two records turned out to disagree with their own aggregates:

- **E2608 ran both arms** on 919 documents / 14,490,005 characters of licensed public-domain prose at the
  identical token budget (19,660,800 positions, seed 7, one shared tokenizer `b597eb34f13d9058`). The
  3,413,760-parameter rotary decoder reached **1.6865 bits per character** on held-out documents against
  **1.9043** for the 1,037,056-parameter transformer; both beat unigram (3.2263 / 3.2265) and uniform
  (5.5661 / 5.5666), and **both selected step 2,400 — the ceiling — with validation loss still falling**. The
  record states the confound rather than burying it: the arms differ 3.3× in parameters and 2× in context, so
  this is not a controlled architecture result.
- **`chakaso-base@0.1.0` is released at Level 2** of [ADR-0039](../decisions/ADR-0039-three-level-model-release-gate.md):
  contract, card, exported artifact and clean-install verification, with **Level 3 withheld on the generation
  measurement** — mean bigram repetition 0.5538 over five greedy continuations, every sample truncated at its
  bound, no sample a reader would keep.
- **The records were corrected against their own reports.** E2606's step claim and its spread arithmetic, and
  E2607's transposed standard deviation and its gap range, now carry dated *Corrections applied after the run*
  tables, and the aggregates (`results.json` for both) are committed so a reader can re-derive them without the
  git-ignored `data/` tree.
- **`docs/architecture.md` had claimed six rules were test-enforced; four were not.** Three gained checks on
  2026-10-24 (the CLI-import direction, ADR-0003's identifier ownership over the model path, and the numpy
  admission with a staleness guard), each falsified by adding a violating module; the fourth — model metrics
  reported separately from harness metrics — cannot be checked mechanically and is now filed as
  [K-011](KNOWN_ISSUES.md). [K-012](KNOWN_ISSUES.md) files the unlabelled evidence-context rendering that
  design rule 6 implies is versioned.

What does **not** change: the runtime's default model is still the development double, no model answers a
grounded question (K-001), nothing here has met a *workload* — a corpus that is not Chakaso's own writing is
not a task anybody needed doing — and P29 (calibration) and P32 (runtime consumption of the sufficiency
decision) stay deferred by the same ADR that deferred them. The degeneration story has moved, and only partway:
E2605–E2607's samples were exact repeating blocks, and E2608's decoder arm is the first artifact measured here
with **zero periodic runs of three or more and zero tail loops** — its repetition is phrase-level (*"the Error
of the Emperor of the Emperor of the Soule of the Soule"*) rather than a metronome, at a mean bigram repetition
of 0.5538 with every sample still hitting its token bound. Less degenerate is not usable.

Remote CI is no longer one tier. `.github/workflows/ci.yml` runs `checks` dependency-free, `train` with
numpy, and `model-path` with torch from the CPU wheel index plus the strict type check over every module, and
all eight jobs have been **read back green** from GitHub's runners (run `39704678913`, 2026-10-22). Getting
there is the part worth keeping in view: the first push of that file failed on a Windows-only attribute that
every local gate had passed, and the second failed an assertion finer than float32 can express — two defects
the old single-tier CI could not have found because they lived in the tiers and the operating system it did
not use (K-009 records both, closed).

This file is the authority on what exists. If it disagrees with any other
document, this file is right and the other document is a defect.

A private planning note is never evidence that something is implemented.

## What exists

| Thing | Where | Notes |
| --- | --- | --- |
| Repository conventions | `.gitignore`, `.gitattributes`, `.editorconfig` | Private docx pack excluded by `.gitignore` and guarded by a test |
| License | `LICENSE` | Apache-2.0; rationale in ADR-0004 |
| Public documentation | `README.md`, `docs/*.md`, `docs/research/` | Specifications with mandatory status labels |
| Decision records | `docs/decisions/` | ADR-0001 to ADR-0051 (0037: the reference model is sized by measured throughput, with a token-matched comparison arm; 0038: the local serving adapter is standard-library HTTP, bound to loopback, and serves only a trained model; 0039: a model release is gated at three levels — artifact contract, reproducible integration, useful behaviour — and the level is awarded on evidence in the model card, where Levels 1 and 2 are met for `chakaso-base@0.1.0` and Level 3 is withheld; 0040: document-boundary attention masking is opt-in and off by default; 0041: the next target is a general base with a technical mixture, and the next unit is data, not architecture; 0042: held out means held-out works; 0043: training stages are separated by what changes and entered by gates; 0044: a vocabulary a record cites is committed beside it; 0045: training composition is declared as a share of the token budget; 0046: a checkpoint records the tokenizer's frequency floor as an optional field; 0047: a pinned corpus declares the digest of the text it ingests; 0048: the pre-tokenizer is a named part of a vocabulary's identity; 0049: a run names its optimizer's betas, epsilon and decay policy instead of inheriting them from the library, and can exempt the one-dimensional parameters from decay — off by default, and measured against its own control by E2631 (**N-b**: nothing measurable, Δ(O1) −0.003499 against a 0.0062 tie margin, so the exemption stays off on evidence rather than on the size of the group); 0050: a run can write a usable model at each declared evaluation point, so one training curve can be measured at several learning stages; 0051: the space-prefixed pre-tokenizer is adopted as the rule a new fit uses when its caller names none, the rule an artifact with no key means is pinned to a constant that does not move with the default, and a protocol that fits a vocabulary must name its rule) |
| Contribution guide | `CONTRIBUTING.md` | |
| Agent contract | `AGENTS.md`, `docs/agent/` | |
| Python package | `src/chakaso/` | Installs; typed; `py.typed` ships |
| CLI | `src/chakaso/cli.py` | 13 commands: `--version`, `info`, `capabilities`, `config show`, `chat`, `retrieve` (with `--source` to scope a query), `sources list|show`, `evidence show`, `benchmark retrieval|correction|strategies|semantic|grounded`, `experiment run`, `experiment model` and `experiment study` (both model-path actions need the optional `[train,nn]` extras and are thin handlers over `chakaso.training.subword_experiment` / `chakaso.training.seed_study`, importing torch lazily so a dependency-free install reports what is missing instead of failing at import; `study` also takes `--collect-only`, which rebuilds an aggregate from the reports on disk without training), and `corpus restore|verify|declare|prepare|report` (dependency-free: recover a pinned corpus from the revision that recorded it, check a snapshot or the tracked tree against its manifest and exit non-zero on drift, write a dataset catalogue from files already downloaded, verify a catalogue's declared digests and pin the snapshot training reads, and measure a pinned corpus into a data card), `storage check|migrate`, `answers list|show|lineage`, and the release lifecycle `model inspect|verify|export|generate|stream|score|serve` (every one a thin handler over the Python API: `inspect` prints `describe()` plus the release contract when the path is a release directory, `verify` re-hashes a release's artifact against its own document, `export` assembles a distributable directory from a run's work directory, `generate`/`stream` take the boundary's own decoding parameters (`--temperature --top-k --top-p --seed --stop --repeat-penalty --max-new-tokens`) and `stream` cancels the run at a step boundary on Ctrl-C, `score` returns the held-out cross-entropy and refuses an adapter that cannot measure it, and `serve` starts the local endpoint and blocks); `chat` builds its graph through `chakaso.app` and drives the runtime, and a follow-up that explicitly names a stored `ans_…` identifier routes into a reassessment rather than an ordinary reply (ADR-0029); after each recorded turn the shell prints the answer's identifier on stderr so a later turn can name it; `sources`/`evidence` inspect the in-memory corpus built from `--file` documents and are explicit that no durable source index exists. Untrusted document text is rendered inert on the human-readable paths via `chakaso.core.safe_for_terminal`. **No library module may import this one** — `test_no_library_module_imports_the_command_line_interface` is what keeps that structural rather than aspirational |
| Application composition | `src/chakaso/app.py` | `build_application(loaded, …)` is the single place a resolved `Config` becomes the runtime's dependencies: model via the registry, the configured answer store (`memory` or durable `sqlite`, never a silent downgrade), retrieval services over a corpus, the planner at the configured strategy/limits, and the manager. Since ADR-0029 the application also composes a deterministic reassessment trigger with the existing reassessment boundary (`Application.reassess_followup`), gathering a follow-up's evidence read-only through the runtime; a named-but-unknown or ambiguous target raises the boundary's typed errors. Every dependency is injectable for tests (ADR-0026) |
| Configuration | `src/chakaso/config/`, `configs/default.toml` | Typed schema in sections (`model`, `storage`, `retrieval`), explicit loading, per-value provenance; `model` selects the adapter and (for the trained adapter) a `checkpoint_path` that defaults to empty so nothing loads by default; storage defaults to the in-memory backend so nothing is written; `retrieval` selects the strategy (`lexical`/`dense`/`hybrid`), `top_k`, hybrid fusion knobs and an ingest size bound, and whether grounding is on at all |
| Core primitives | `src/chakaso/core/` | Content-derived identifiers, SHA-256 hashing, terminal-safe rendering of untrusted text (`safe_for_terminal`), staged all-or-nothing artifact writes (`atomic.staged_write` / `write_text_atomically`, which also guarantees a written file's bytes are the characters a digest was computed over), error base |
| Model boundary | `src/chakaso/models/` | The interface a developer actually uses, and the runtime around it. `LanguageModel` protocol and capabilities (`TOKENIZE`, `STREAMING`); a registry that selects an adapter by name — and, for a trained one, by the checkpoint it is given — in exactly one place (ADR-0002); `chakaso.models.load_model(path)`, which takes a checkpoint **or a release directory** and verifies the release's checksum before reading a weight; `GenerationParams` as the whole bounded-decoding surface (temperature over a stated range, top-k, top-p, a seed, `stop_sequences`, `stop_token_ids`, repeat penalty, `max_new_tokens`) with one validation point so a request and a configuration cannot disagree about what a number means; `GenerationResult` carrying `token_ids`, `new_tokens`, `prompt_tokens`, `truncated` and `stopped_by`, and `FinishReason` distinguishing end-of-text, budget, context ceiling and caller cancellation; `decoding.py` (`TokenSelector`, `StopScanner`, `AbortSignal`, `truncate_prompt`) as pure dependency-free policy the adapters compose rather than reimplement; `formatting.py` with **versioned** prompt templates — `chakaso-plain-v1` is the default because that is the shape the measured runs were produced with, and `chakaso-role-labelled-v1` is opt-in, not a claim about instruction following; `release.py`, the `chakaso-model-release/1` document that states identity, capabilities, licence, limitations and the artifact's own digest, with `CorruptedReleaseError` and `IncompatibleReleaseError` separating "unreadable" from "not this schema"; and `describe()`, so a caller can ask a loaded runtime what it is. Every adapter inherits the same contract suite |
| Model implementations | `src/chakaso/models/deterministic.py`, `trainedchar.py`, `nntransformer.py` | Three adapters behind the boundary. `deterministic`: a development double only — the default, the only one `configs/default.toml` selects, and the one the serving adapter refuses outright. `trained_char` (P25): loads an E2601-class trained character checkpoint, rebuilds its bound vocabulary, generates greedily within `max_new_tokens`, declares `development_double=False` with a real `TOKENIZE` capability, and its model is a 984-parameter toy. `subword_transformer` (P31, extended for the second family): loads either checkpoint schema — `chakaso-transformer-checkpoint/1` or `chakaso-decoder-checkpoint/1` — rebuilds the architecture named inside it, decodes with the tokenizer stored in the same artifact, generates greedily or by temperature/top-k/top-p sampling with a seed, stops on a stop sequence or the document separator, streams through the boundary's `stream()` as a real step loop that observes cancellation, scores a text in nats with the same arithmetic the experiment uses, and declares itself not the double. Its `display_name` derives from the artifact's declared family since 2026-10-24 (`Rotary Decoder` for `chakaso-decoder-checkpoint/1`, `Subword Transformer` for the other) and names no corpus: the string it replaced asserted the model was "trained on the project's own documentation", which was false of every checkpoint since E2607 and of the released one, and it is printed by `chakaso model inspect`, served at `/v1/models` and stored in answer provenance. What has been measured through it is E2605's 643,840-parameter Transformer (1.8794 ± 0.0077 bpc over five seeds, generations looping) and E2607's runs on externally licensed prose; the rotary decoder family is now measured too: **E2608 (2026-10-22) trained both arms on the same 19,660,800 positions of the pinned licensed corpus with the same seed, and the 3,413,760-parameter decoder reached 1.6865 bits per character on held-out documents against 1.9043 for the 1,037,056-parameter transformer, both under unigram 3.2263 and uniform 5.5661** — with the confound stated in the record, because the arms differ in parameters and context, not only in architecture. Both arms selected the 2,400-step ceiling with validation still falling, and both arms' generations no longer contain exact cycles (0 tail loops, mean bigram repetition 0.5538 for the decoder) while remaining repetitive, bound-truncated, unusable text. Both trained adapters are opt-in behind their extras (lazy registry imports, so `import chakaso.models` stays dependency-free; a missing extra or an incompatible checkpoint is a named `ModelError`, never a silent fall back to the double). **No useful language model exists.** |
| Local serving adapter | `src/chakaso/serve/` | **Implemented.** `app.py` is request logic with no socket in it — `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`, OpenAI-shaped bodies, and a refusal naming the field for every part of that shape it cannot honour (`n`, `best_of`, `logprobs`, `echo`, `user`, `suffix`, an over-long prompt, an out-of-range temperature, `stream: true` against a model that cannot stream). `server.py` is the transport: `http.server.ThreadingHTTPServer` from the standard library, no framework, `127.0.0.1` unless an operator names another address, a semaphore that turns a generation over the ceiling into a 429 with `Retry-After` rather than a silent queue, chunked server-sent events, and a client that hangs up mid-stream cancelling the generation through the boundary's own `AbortSignal`. `load_serving_model` accepts a checkpoint or a verified release directory and **refuses the development double** — no configuration makes this endpoint answer from canned text. Tested over a real socket: 49 tests covering event order, the `[DONE]` marker, cancellation observed as tokens actually stopping, an oversized body refused before it is read, and `stop()` on a service that never started. **It has been run against a trained artifact end to end**: `tests/test_vertical_slice.py` starts it in front of a decoder this repository trained inside the test and asserts the completion body comes from that model, and the clean-install check served `chakaso-base@0.1.0`'s release directory over `/v1/models` and `/v1/chat/completions`. **What has not been measured is whether anyone should want the text it returns** — see the model card. No authentication is offered, and none is implied: binding beyond loopback is a decision an operator states, and no CI job starts the server as a process (`model serve` is exercised through the library and the CLI handler in the slice, not by a runner-side socket) |
| Reference release | `MODEL_CARD.md`, `data/experiments/E2608/release/`, [ADR-0039](../decisions/ADR-0039-three-level-model-release-gate.md) | **Implemented at Level 2.** `chakaso-base@0.1.0` is the E2608 decoder arm exported as a release directory — checkpoint, run report and contract, digest-verified at load, five stated limitations, licence terms for weights and corpus. Gate verdicts: **Level 1 artifact contract — met**; **Level 2 reproducible integration — met** (preregistered record, pinned snapshot, clean-install vertical slice through the packaged wheel, three-tier CI); **Level 3 useful behaviour — not met, and not claimed**, withheld by the generation measurement rather than by modesty. Bytes stay out of Git: the artifact lives in `data/`, is cited by SHA-256, and is rebuilt by the record's commands |
| Evidence records | `src/chakaso/evidence/` | `SourceRecord`, `EvidenceChunk`, `EvidencePack`, typed source references (web/file/text, ADR-0011), URL canonicalization, citation resolution |
| Normalization | `src/chakaso/retrieval/normalize.py` | Deterministic representation normalization (line endings, Unicode NFC, blank lines) before chunking |
| Chunking | `src/chakaso/retrieval/chunking.py` | Document text to evidence chunks: section-bounded, non-overlapping, deterministic (ADR-0010) |
| Ingestion | `src/chakaso/retrieval/ingest.py` | Reads one explicitly named local text/Markdown file, or supplied text, into a source record and its chunks; never crawls |
| Corpus | `src/chakaso/retrieval/corpus.py` | In-memory set of sources and chunks for retrieval: idempotent add, deterministic enumeration, provenance guard |
| Lexical retrieval | `src/chakaso/retrieval/lexical.py` | Deterministic BM25 index and retriever behind a `Retriever` protocol: ranking, top-k, source filter, inspectable explanations |
| Dense retrieval | `src/chakaso/retrieval/embeddings.py`, `dense.py` | An `EmbeddingModel` boundary with a deterministic **non-semantic** fixture double, an exact in-memory dense index, and a `DenseRetriever` behind the same `Retriever` protocol; results carry the strategy that produced them (ADR-0023). No real embedding model, no vector store on disk |
| Hybrid retrieval | `src/chakaso/retrieval/hybrid.py` | A `HybridRetriever` that composes the lexical and dense retrievers with transparent reciprocal-rank fusion, returning one ranking tagged `hybrid` where each result carries `HybridProvenance` — the lexical and dense ranks/scores that fed it (ADR-0024). Deterministic and offline; over the fixture embedding it re-ranks token overlap, not meaning |
| Retrieval orchestration | `src/chakaso/retrieval/service.py` | `RetrievalService.search`: query → ranked `EvidencePack` with recorded scores and preserved provenance; an empty result makes an empty pack, never invented evidence |
| Evidence sufficiency | `src/chakaso/retrieval/sufficiency.py` | A deterministic, offline, numpy-free **decision** layered additively over retrieval (ADR-0032): the retriever still returns top-k, and a policy decides whether the pack is adequate evidence. `DiscriminatingTermSufficiencyPolicy` reports `sufficient` only when a retrieved chunk shares a query term that is a **non-function-word** and rare in the corpus (document frequency ≤ `max_document_fraction`), naming the discriminating terms so the verdict is inspectable; empty pack/corpus is `insufficient`. It is **not a calibrated confidence** — it holds only over a narrow corpus-specific band (E2604) — it does not change retrieval's candidates, forbidden-hit ranking, or the runtime (which does not yet act on it, P32); measured today via `chakaso benchmark grounded --sufficiency` |
| Query planning | `src/chakaso/planning/` | A deterministic `QueryPlanner` boundary (ADR-0022): a typed `QueryPlan` (mode, normalized + original query, source constraints, top-k, reuse flag, explanation, planner version), meaning-preserving `normalize_query`, and `DeterministicQueryPlanner` deciding per turn whether to retrieve lexically, reuse the conversation's prior sources for a follow-up, or retrieve nothing. Not an LLM; lexical, dense and hybrid retrieval are all backed by retrievers (ADR-0022/ADR-0024) |
| Conversation state | `src/chakaso/conversation/state.py` | Immutable, append-only turns with provenance; topic, entities and open questions |
| Conversation manager | `src/chakaso/conversation/manager.py` | Conducts one turn: context projection, model call, validation, evidence and citation recording. Transactional (ADR-0008) |
| Retrieval-aware runtime | `src/chakaso/runtime/` | `RetrievalAwareConversation` composes planner → retrieval (lexical/dense/hybrid) → model → claims → citation validation → grounding → `AnswerRecord` → store as a thin coordinator, not a monolith (ADR-0025): retrieval optional, turn atomicity preserved, the planner decision and retrieval strategy recorded as provenance/metadata, and a structured, citation-safe evidence context rendered for the model. Runs the deterministic double; no model, no semantic claim |
| Conversation shell | `chakaso chat` | Interactive (`--message` for one-shot). Grounds turns through the retrieval-aware runtime over any `--file` documents, records each answer to the configured store, and states in its own output that the engine is a development double, names the active strategy, and says whether answers persist. `--no-retrieval` runs it ungrounded |
| Retrieval CLI | `chakaso retrieve` | Ingests named local files, runs lexical retrieval, prints ranked evidence with provenance. Local and offline |
| Benchmark CLI | `chakaso benchmark` | Runs the retrieval, correction, strategy-comparison, semantic-evaluation, or **grounded-answer** development benchmark over its synthetic fixtures and prints a text or deterministic JSON report that labels itself a development instrument (`strategies` measures lexical/dense/hybrid and reports measured deltas; `semantic` scores the only available judges — a fixture and two probes — over the labelled semantic dataset, measuring the harness, never semantic capability; `grounded` runs E2603's workload across answer providers and splits, and takes `--sufficiency` to measure the ADR-0032 decision). Local and offline |
| Web fetcher | `src/chakaso/retrieval/acquire.py`, `policy.py`, `netguard.py` | Opt-in, bounded HTTP fetch under a `FetchPolicy`; scheme/size/redirect/timeout/destination rules. Off every default path (ADR-0012) |
| Web ingestion & cache | `src/chakaso/retrieval/html.py`, `web.py`, `cache.py` | Narrow HTML reader turns fetched bytes into the same evidence records as a local file; an opt-in in-memory cache avoids refetching |
| Evaluation | `src/chakaso/evaluation/` | Pure metric functions (recall@k, precision@k, MRR, duplicate + unresolved-reference counts, latency observation), and `evaluate_answer`, which combines citation and grounding results into separate answer-evaluation dimensions (`evidence_coverage`, `is_grounded`). No merged quality score and no model-quality number. `semantic_benchmark` adds a versioned, hand-labelled synthetic dataset and a deterministic scorer (accuracy, per-class precision/recall, confusion, unresolved + error handling) — a development instrument that measures the harness; the only judge is a fixture and its perfect score is structure-replay, not semantic capability (ADR-0027) |
| Benchmark | `src/chakaso/benchmark/` | Versioned case schema, strict JSONL/manifest loader, synthetic development fixtures, a retrieval runner and reports; a correction benchmark (cases, dataset versioning, a runner over `reassess`, per-case + aggregate metrics, text/JSON reports, pinned fingerprint). Development instruments, not scientific benchmarks. A grounded-answer evaluation sub-module (ADR-0031, P27) adds a *distinct* workload: provenance-bearing `GroundedCase`/`GroundedSource`/`GroundedProvenance` schema, a `GroundedDataset` that refuses dangling evidence, duplicate cases and development/held-out split leakage, a strict loader (`grounded_loader`), a self-authored Apache-2.0 workload (`ga-kestrel-library`, 13 passages / 14 cases, pinned content fingerprint `d2d2ee00d117b88a`), an evaluation runner (`grounded_runner`) composing `RetrievalService` + `evaluate_answer` through injected answer providers (an oracle that measures the harness and a non-answering provider that reflects that no model answers today), per-stage failure classification (retrieval / generation / evaluation), hand-checkable metric primitives (`grounded_metrics`, dimensions never merged), deterministic text/JSON reports (`grounded_report`), and `chakaso benchmark grounded`. It evaluates the pipeline and retrieval, not answer capability — there is still no model that answers (K-001) |
| Claims | `src/chakaso/claims/` | Immutable `Claim` with a content-derived `ClaimId` and a `ClaimStatus` that records what the supplied evidence supports — never truth. A replaceable `ClaimExtractor` boundary (structured + a documented sentence heuristic) and claim/evidence links (ADR-0014). No trained extractor |
| Citation validation | `src/chakaso/citation/` | Structural citation checks against a supplied pack (valid / unknown / irrelevant / uncited) plus citation precision/recall. Decides presence and expected-match, never that a source proves a claim |
| Grounding | `src/chakaso/grounding/` | `GroundingEvaluator` boundary: a structural evaluator (supported / unsupported / not_evaluated) and a manual evaluator that is the only path to contradicted / uncertain; a `Contradiction` names no winner (ADR-0015). A `SemanticJudge` / `SemanticGroundingEvaluator` boundary exists (ADR-0019) carrying evaluator name + version, a rationale, named conflicts and an explicit `SemanticJudgeError` recorded as not-evaluated — never support (ADR-0027) — but its only implementation is a caller-supplied fixture; `describe_semantic_capability()` reports that no real semantic judge exists |
| Answers & persistence | `src/chakaso/answers/` | `AnswerId` is a per-event typed identifier, not a content hash (ADR-0017). An immutable `AnswerRecord` ties turn + model + evidence + claims + evaluation + a `correction_of` link by reference, and now persists a typed, immutable `evaluation_provenance` snapshot — the citation/grounding/reference outcomes and evaluator name+version the turn itself reached (ADR-0028) — while the live `AnswerEvaluation` stays recomputed and unpersisted. `AnswerStore` boundary with two append-only, integrity-checked backends: in-memory `InMemoryAnswerStore` (the default) and a durable `SQLiteAnswerStore` built on the standard library (ADR-0018, ADR-0021). The durable store is proven by a test to survive a process restart, and is opt-in, so nothing writes to disk unless it is selected |
| Correction foundation | `src/chakaso/correction/` | The reassessment decision rule (retain / qualify / correct / abstain / needs_review, ADR-0016), `reassess` over the grounding boundary, an append-only `CorrectionRecord`, structural correction metrics, a follow-up helper (`reassess_followup`), an application-level `reassess_stored_answer` / `reassess_and_record` over a stored answer, and a deterministic `DeterministicReassessmentTrigger` that reads a follow-up for an explicit `ans_…` reference (intent only — it never reassesses anything itself, ADR-0029). Decides and records; produces no revised prose (there is no model) and is not an autonomous loop — a follow-up must name a stored answer, and the composition is explicit |
| Experiments | `src/chakaso/experiments/` | `Experiment` (hypothesis + benchmark + configuration) and a content-fingerprinted, environment-separated `ExperimentResult`; `run_experiment` drives a development benchmark (the retrieval runner honours a configured `retriever` strategy); `compare_results` is a deterministic regression baseline that refuses incompatible versions, and `compare_retrieval_strategies` measures lexical vs dense vs hybrid over the same fixtures (ADR-0020). No tracker, no database, no model |
| Training (experimental) | `src/chakaso/training/` | The from-scratch training pipeline ADR-0005 reserved, in three dependency tiers. **Dependency-free**: a self-authored corpus (`chakaso-toy-char-v1`), a deterministic character vocabulary, leak-free splits, a validated `TrainingConfig`, uniform/unigram baselines, and since P30 the whole data layer for a real corpus — `manifest` (per-document SHA-256 over normalized text, licence, source, typed drift refusal), `data.split_text_units` (whole-document three-way split, deduplicated by content before selection), `subword` (byte-level BPE with a named pre-tokenizer, deterministic tie-breaking, self-describing checksum-verified record), `packing` (fixed-length next-token examples, dropped tail reported, optional per-token document identifiers for ADR-0040's opt-in boundary mask), `model_metrics` (bits per character / nats / perplexity / accuracy through one arithmetic for any identifier space), `snapshot` (recover a pinned corpus from a revision of the local history through a `RevisionReader` seam, materialize it, and run the same `verify_corpus` check a fresh preparation runs before writing a checksum-verified snapshot with an acquisition block), `source_corpus` (turn a downloaded licensed text into a pinned corpus offline: strip by the source's own markers, chunk at whole-paragraph bounds, record URL + byte digest + retrieval date + licence statement) and `generation_eval` (repetition ratios, longest repeated block, cycles anywhere and periodic tails, length/termination/refusal, over the `LanguageModel` boundary, with its interpretation limit carried in the payload; a typed `ModelError` is recorded as **refused** and anything else as **crashed**, because a model that correctly declines to continue nothing is not a model that fell over — and `quality_eval` (since 2026-10-29; dependency-free, **Experimental**: held-out prompts drawn by a versioned procedure from a split's test side, each with its real continuation as a human reference; word-level distinct-n, whitespace-collapsed loop and periodic detection and a U+FFFD count per decoding configuration and seed; two-sided gates declared as data; deterministic and stream-equals-generate checks; report comparison refused across different prompt sets; reachable as `chakaso model quality`; its gates are necessary, not sufficient, for quality — K-020) and `subword_experiment.run_experiment` attaches the suite's output, the sampling throughput it measured and the process's peak resident memory to every report it writes, so a run states what it emitted instead of leaving that to a later hand). **`[train]`** (numpy, ADR-0030): the tiny causal character model with hand-derived, every-scalar-verified gradients, Adam, a full-batch loop recording a held-out curve, a mini-batch loop over the same model, the JSON checkpoint (schema/2), held-out evaluation and the E2601/E2602 drivers. **`[nn]`** (torch, ADR-0034): `transformer` (decoder-only causal, pre-norm, GELU, tied head, parameter count derived from the config), `decoder` (the second family ADR-0037 chose by measurement: rotary positions, RMSNorm, explicit q/k/v/o without biases, GELU feed-forward, tied embeddings, depth-scaled residual init, an ignore-index target mask and a key/value cache that makes incremental decoding the same computation as a full forward pass), `nn_training` (mini-batch AdamW with warmup and cosine decay to a stated floor, an opt-in document-boundary attention mask that refuses untracked examples, gradient accumulation over an effective batch size, clipping, validation-selected early stopping, throughput measured over gradient time only, a completion class saying whether the run converged, hit its budget or was stopped by request, a graceful stop signal and an experiment-level resume that refuses a changed identity and allows a longer budget), `nn_checkpoint` (ADR-0035: one checksummed file, tokenizer inline, `weights_only=True`, usable vs resumable kinds, and two architecture families each with its own schema), `nn_evaluation` (batched scoring shared with the model boundary's `score`), `subword_experiment` (the experiment driver: trains either family from a declared corpus snapshot with a required corpus fingerprint and its own split seed, reuses a fitted tokenizer from a cache keyed to the inputs that produced it, and writes a report that states its own budget outcome) and `seed_study` (declared seeds over one protocol, one directory per run, aggregation rebuilt from the reports on disk, protocol identity enforced on reuse and on rebuild, mean / sample SD / median / range with no interval, and since 2026-11-05 the automatic recovery of an interrupted seed from the checkpoint that seed's own run wrote — addressed by the path this run would have written it to, verified by the same `verify_resume_compatibility` an explicit `--resume-from` goes through, and skipped entirely for a seed that already has a report or one the operator declared a rerun of; ADR-0053). `dataset_catalog` and `dataset_report` (dependency-free) sit in front of all of it: a catalogue pins each external source by URL, digest, licence and retrieval date and ingests through a digest-keyed cache, and an auditing pass reports composition, length percentiles and exact plus near-duplicate groups with the candidate pairs it actually examined. None of it is re-exported, so `import chakaso.training` stays dependency-free and only named modules import torch (enforced by a hygiene test). No application logic imports the training package; the only readers of its checkpoints are the two optional adapters, and the E2605 driver generates through `chakaso.models.load_model` so the public path is the one under test |
| Experiment records | `experiments/E2601/record.md` … `experiments/E2637/record.md` (36 experiment records — E2601–E2608, E2610–E2637 — thirty-four of them carrying a measured result, and two preregistered: [E2636](../../experiments/E2636/record.md), with no arm run, and [E2637](../../experiments/E2637/record.md), running. The five added by this phase, E2630–E2634, were each preregistered and committed before their run, their fits or their scoring: E2630 at 2026-11-03T19:56:53Z, E2631 38 seconds before its arm, E2632 33 minutes before its fits, E2633 69 minutes before its scoring, E2634 76 seconds before its passes. A hygiene gate fails if a numeric census in this table or in the README drifts from the directories on disk and the parser's own command list. E2617–E2625 were measured on 2026-11-02/03, E2626 through E2630 on 2026-11-03/04, E2631–E2634 on 2026-11-04. See the blocks above and the research-log entries of those dates) | Thirty-four measured experiments, and they are the project's only measured results. E2601/E2602: a randomly-initialised 984-parameter character model whose held-out next-char cross-entropy beats both uniform (3.3322) and unigram (3.0531) baselines — 1.6650 nats best, 2.4946 final — and across five seeds with a three-way split and validation-selected early stopping, mean test loss **1.7978 ± 0.1767 nats**, below both baselines on every seed, with the step-300 final loss (mean 2.7804) worse on every seed: the overfitting is systematic, not one lucky partition. E2603/E2604: the grounded-answer evaluation baseline over the self-authored P27 workload (retrieval recall@k 0.8182 / MRR 0.8636, held-out recall@k 1.0, 3 forbidden hits and 3 false retrievals reported) and the evidence-sufficiency decision measured against it (**100% accurate on the workload**, 0 answerable cases wrongly abstained, a documented corpus-specific threshold band ~0.23–0.31); both measure the harness and retrieval, never a model, since no model answers in that path. E2605: the first Transformer, trained from random initialization on the pinned 71-document corpus with its manifest and machine-readable report committed — held-out **1.8657 bits per character** (643,840 parameters, 2.6936 nats/token, perplexity 14.79, token accuracy 0.4501) against **3.1343** for the character architecture, 3.3224 unigram, 4.8010 uniform; early stopping selected step 1380 of 2400 and the un-stopped model was 0.1434 nats worse; three committed generations loop. E2606: five pre-declared seeds of the same protocol, **1.8794 ± 0.0077** against **3.0937 ± 0.0267**, every seed under every baseline, the seed-7 run reproducing E2605's artifact tensor-for-tensor from a corpus recovered out of git history. E2607: the same protocol on three externally licensed Project Gutenberg texts — **2.0176 ± 0.0118** against **3.2218 ± 0.0153**, so the architecture gap survives a change of data (1.2042 against 1.2143) — and no run early-stopped, which makes its level a budget floor rather than a converged loss. E2608: the rotary decoder against the measured transformer, token-matched at 19,660,800 positions on a 919-document licensed corpus, **1.6865** against **1.9043** bits per character with both under unigram 3.2263 and uniform 5.5661, both arms still truncated at the ceiling, and the generation suite recording zero tail loops in either arm. E2610: the calibrated decoding sweep on the released checkpoint, which found the repetition is a property of greedy decoding of a human-diverse distribution, not a pipeline defect, and that no decoding setting produces coherent text. E2611: the capacity- and context-matched decoder against E2608's transformer at ~1M parameters, **1.8077** against **1.9043** bits per character, a 0.0966-bit bundle effect outside the declared ±0.02 band, both arms still truncated at the ceiling. E2614: five seeds of the 3,413,760-parameter decoder at one configuration, whole-pack bits per character 2.05587 with sample standard deviation 0.00337 (prose 0.00226, mathematics 0.01232); the first measured seed noise of the decoder. Every one of them is one seed or a handful of self-authored fixtures, and none of them is a workload. Format per `docs/internal/experiments/README.md` |
| Tests | `tests/` | **2,890 pass / 1 skip** with `[train,nn]`, **2,346 pass / 25 skip** with `[train]` only (numpy, no torch) and **2,257 pass / 35 skip** dependency-free, all three measured 2026-11-05 on Python 3.13 **on Windows 11** on this head — the machine CI did not run anything on until that day; the same three tiers run on the Linux runner as `core`,
`train` and `model path`, plus a fourth `windows` job that runs this tier's extras and strict type check on a
Windows runner — read back on 2026-11-05 at `efe48a8` as all nine jobs success, [run
41919662316](https://github.com/bhogesararam23/chakaso/actions/runs/41919662316): core 3.13 **2,256 / 36**, train
3.13 **2,345 / 26**, model path 3.13 **2,889 / 2**, and windows model path 3.13 **2,889 / 2** with its
checkpoint-restoration (54) and seed-study-recovery (155) steps green. The model-path mypy configuration is clean over 174 files and the default one over 125, and `mypy --platform linux` over the same 174 (the check AGENTS.md's platform trap asks for, run on the machine that would otherwise be the only one that never sees it); the `[train,nn]` figure includes `tests/test_repository_hygiene.py`; the skips are the numpy- and torch-gated training/adapter tests. Every tier reports one more skip and one fewer pass on the runner than the same head does locally, and the difference is accounted for rather than waved at: the hygiene test that checks the private documentation pack is *untracked* skips where the pack does not exist at all, which is the runner's case and not this working tree's. The suite covers package, CLI (incl. `retrieve`, `benchmark` and `experiment`, and the retrieval-aware `chat` wiring — corpus grounding, `--no-retrieval`, strategy/top-k overrides, durable-store recording, and `benchmark grounded` across providers/splits/`--sufficiency` with JSON determinism), configuration (incl. the `retrieval` section: defaults, strategy pattern, numeric limits, boolean `enabled`, provenance), application composition (`chakaso.app`: the configured store is used and never silently downgraded, strategy/top-k/enabled change real runtime behaviour, SQLite-backed answers survive a reopen, sqlite-without-path is refused, corpus building bounds file size, close is idempotent), identifiers and hashing, source identity, model boundary, evidence, normalization, chunking, ingestion, corpus, lexical retrieval, **retrieval evidence sufficiency** (ADR-0032: discriminating-term policy over empty/single-doc/all-stopword/morphology-miss cases, protocol conformance, and a read-only-ness check that it never mutates the pack), dense retrieval (embedding double, exact index, retriever), hybrid retrieval (reciprocal-rank fusion, per-component provenance), retrieval orchestration, end-to-end pipeline, fetch policy and netguard, HTML/web ingestion, cache, evaluation metrics and answer evaluation, benchmark identity/cases/loader/fixtures/runner/report and the correction benchmark, claims/extract/links, citation validation, grounding and the semantic boundary, correction decision/reassess/record/metrics/follow-up/service, answer identity/record/store/serialization and the durable SQLite store (restart, rollback, schema, integrity) with a two-backend conformance suite and conversation integration, experiments (model/runner/compare), security/determinism/reproducibility regressions (the no-network import guard covers `chakaso.app`), conversation state and manager, query planning (mode/normalization/plan invariants/deterministic rules), retrieval-aware runtime (plan→retrieve→record, atomicity, provenance), retrieval-strategy comparison (measured, deterministic lexical/dense/hybrid), end-to-end grounded-turn + restart integration and untrusted-content security checks, the explicit reassessment trigger (deterministic intent detection over valid / none / ambiguous / malformed references) and the composed `Application.reassess_followup` (valid, unknown-target, ordinary-follow-up and ambiguous routes; append-only integrity where the original answer is never mutated; SQLite restart conformance) and its reachability from `chakaso chat`, the grounded-answer evaluation workload (schema invariants, provenance refusal, dataset integrity and split-leakage, the pinned workload content fingerprint, strict-loader validation, hand-checkable metric primitives, runner pass/abstain/fail paths incl. per-stage failure classification and the answered-cases-only coverage denominator, evidence-sufficiency measurement, deterministic reports, and CLI integration), the training pipeline (dependency-free corpus/tokenizer/split/config/baselines, and numpy-gated model/finite-difference-gradient/checkpoint/evaluation/loop/experiment incl. that a trained model reproducibly beats both baselines), **the model path** (dependency-free: manifest discovery/verification/drift refusal and snapshot round-trips, document split with dedup and leakage refusal, BPE training determinism with per-occurrence merge counting and totality over Unicode, packing with shifted targets and dropped tails, bits-per-character arithmetic against hand-computable cases including a separator that costs a prediction and decodes to nothing; `[nn]`: transformer config validation and parameter-count agreement, mask causality, forward-loss against a hand-computed value and sampled finite differences, checkpoint round-trip plus checksum/schema/tokenizer/shape refusal, `weights_only` load, overwrite guard, resume reaching bit-identical parameters, plan/step scheduling, the loop's incremental selection agreeing with the pure rule and refusing when it does not, artifact-scoped evaluation, `load_model` adapter selection, the Transformer adapter's full `LanguageModel` contract incl. sampling and stop semantics, and the E2605 driver end to end on a synthetic root — pinning, splitting, both tokenizations, both baselines, report digest determinism, drift refusal on a re-run and overwrite refusal), **the release contract** (a directory that will not load
without verifying its artifact, a builder that refuses a report whose family contradicts its checkpoint schema,
a required non-empty limitation list, an `export_release` that re-digests the copies it makes, and typed
refusals separating a corrupt document from an incompatible schema), **the serving adapter over a real socket**
(event order, the `[DONE]` marker, a hang-up cancelling generation mid-stream, an oversized body refused before
it is read, `stop()` on a service that never started, and the development double refused by name), **the
vertical slice** (a twelve-step decoder trained inside the test, then load → bounded generation → seeded sample
→ streamed cancellation → score → release → verify → serve, plus a fresh-interpreter probe that reaching a
checkpoint does not import the conversation runtime, and the same lifecycle driven through the CLI handlers), and
**repository governance** (the private pack never tracked and genuinely ignored; the composition-point, torch
and numpy allowlists each with a staleness guard; no library module importing the CLI; no model-path module
minting source identifiers; no secret-shaped or oversized tracked file; both mypy configurations equal in
strictness with an exclusion list that names only optional-dependency modules; the shipped workflow installing
exactly the documented tiers, failing loudly, and covering the serving adapter in the dependency-free tier; the
CI document describing that shipped file rather than an earlier intention; every ADR indexed and numbered
contiguously; and every relative markdown link in the repository resolving). The count ages; `python -m pytest`
does not. |
| CI | `.github/workflows/ci.yml` | Three tiers, and all of them verified **remotely**: `core` on 3.11/3.12/3.13 with `.[dev]`, `train` on the same three with `.[dev,train]`, `model path` on the floor and the latest with `.[dev,train,nn]` from the CPU wheel index plus `mypy --config-file configs/mypy-model-path.toml`. Read back **success across all eight jobs** on every push of the 2026-10-24 documentation audit — `40119588460` (on `733b628`), `40120242998` (on `4d6c2f0`), `40120843190` (on `d8a413e`) and `40121114790` (on `5dce933`) — each with **core 3.13 1,655 passed / 25 skipped, train 3.13 1,736 / 16, model path 3.13 2,028 / 2**, and again on the 2026-11-03/04 campaign pushes (`41733074460` on `a5cde40`, `41740408984` on `9628877`, `41746935106` on `09916cb`, the last with **core 3.13 2,085 / 35, train 3.13 2,174 / 25, model path 3.13 2,678 / 2** and both mypy configurations clean), with wall clocks that differed by nearly 2× between runs of identical test code (the model-path tier: 87.53 s then 48.48 s), which is recorded rather than explained. An earlier head, `39706259071` on 2026-10-22, read core 3.13 at 1,644 / 24 and model path 3.13 at 2,003 / 2. A run is cited for the head it actually checked, and a documentation commit that changes this sentence's own head is verified after it lands rather than claimed by it. Each tier reports one more skip and one fewer pass on the runner than the same head does locally, and the difference is accounted for: the hygiene test that checks the private documentation pack skips where the pack does not exist at all, which is the runner's case and not this working tree's. The tier that installs nothing is the guarantee that the default path needs nothing, and it is also where the HTTP serving adapter is tested — though no tier starts `chakaso model serve` as a process (K-016). [`optional-dependency-ci-matrix.md`](../internal/engineering/optional-dependency-ci-matrix.md) describes the shipped file; K-009 is closed, with the two defects the new tiers found on the way |
| An automatic correction loop that decides on its own when to reassess | **does not exist** | Since ADR-0029 a follow-up that *explicitly names* a stored answer composes into a reassessment through the runtime (a deterministic trigger + the existing boundary), but nothing decides unbidden that a turn needs revising, a vague reference is never resolved by a guess, there is no real semantic embedding, and the model any default path answers with is still the development double |

## What works

- `python -m pip install -e ".[dev]"` installs the package and its dev tools.
- `python -m pytest` passes on Python 3.11, 3.12 and 3.13, which is the range CI
  enforces. Development on the newest interpreter alone is not sufficient: an
  unhashable dataclass default imported cleanly on 3.13 and failed at import on
  3.11, and CI found it rather than the local run.
- `python -m ruff check .`, `python -m ruff format --check .` and `python -m mypy src`
  pass under strict settings. `mypy src` excludes the modules whose types resolve through the optional
  extras, so the model path is checked by `mypy --config-file configs/mypy-model-path.toml`, which passes
  over every module in the package — 157 files measured 2026-10-24 — where `.[dev,train,nn]` is installed.
  Both commands are also run with `--platform linux` and `--platform win32` before a change that branches on
  the operating system, because a green matrix on your platform says nothing about the runner's.
- `python -m chakaso --version` and `python -m chakaso info` report the version,
  Python version and platform.
- `python -m chakaso config show` prints every configuration value with the source
  it came from, and exits non-zero with a specific message when a configuration
  file is missing, malformed, or contains an unknown key or an out-of-range value.
- Source and chunk identifiers can be derived from content and validated from a
  string, which is the path a citation from generated text will take.
- `create_model(config)` builds the adapter named in configuration, and raises
  `UnknownModelError` listing the registered adapters when the name is wrong. Three adapters are
  registered; the default configuration selects the deterministic development double, and the two trained
  ones need their extra installed and a checkpoint path given — a missing extra is a named error, never a
  silent substitution.
- `chakaso.models.load_model(path)` returns a `LanguageModel` from a checkpoint without a terminal, a config
  file or an application import: it selects the adapter from the artifact's extension and declared schema,
  verifies the checksum, and refuses an artifact whose tokenizer, architecture or tensor shapes do not match
  what it claims. `model.generate(messages, params)` then satisfies the shared boundary contract,
  `model.sample(prompt, max_new_tokens=…)` is the bare-string shape an inference caller usually wants, and
  `model.score(text)` returns held-out cross-entropy in nats.
- Asking the double to tokenize or produce structured output fails at the boundary
  with a message naming the model and the capability, rather than returning
  something that looks like an answer.
- A source record can be built from a URL and content, deriving its own identity and
  content hash, and can confirm later whether a given content still matches it.
- The same record type now covers sources that are not web pages: a local document is
  identified by a `file` reference and supplied text by a `text` reference (ADR-0011),
  while a web source's identifier is exactly what it was before. No document is read
  and nothing is fetched yet; a caller hands in the content.
- An evidence pack can be assembled from chunks and sources, and the references in an
  answer resolved against it: resolved citations, unknown identifiers and malformed
  identifiers are reported separately.
- A conversation can be held against the model boundary: `ConversationManager.send`
  records the user turn, projects the recent context, calls the model, validates the
  result, resolves evidence references, records the assistant turn and returns the new
  immutable state.
- A turn is transactional. If the model fails, returns nothing, or attributes its
  output to a different model, the conversation is unchanged and the failure keeps
  its own type (ADR-0008).
- Evidence supplied to `send` is what citations resolve against. A reference the
  model was not given is reported as unresolved and is never resolved to a source
  (ADR-0009).
- `python -m chakaso chat` holds a conversation through the retrieval-aware runtime: interactive
  on stdin, or one message with `--message`. It builds its dependencies with `chakaso.app` from the
  resolved configuration, so the planner decides each turn, lexical/dense/hybrid retrieval runs over
  any `--file` documents, and every answer is recorded in the configured store (in-memory by
  default; durable SQLite when `[storage]` selects it). It prints a notice on stderr naming the
  engine as a development double, the active retrieval strategy, whether the corpus has documents
  (with none, a retrieving turn honestly returns no evidence), and whether answers persist. The
  reply and per-turn grounding go to stderr for the report lines so stdout stays scriptable;
  `--no-retrieval` conducts turns without grounding or planning.
- Document text can be split into evidence chunks with section paths, document
  positions and content-derived identifiers, and those chunks can be assembled into
  an `EvidencePack`. Nothing yet ranks chunks.
- A local document the caller names explicitly (`.txt`, `.md` or `.markdown`) can be
  read into a `SourceRecord` and its chunks — identified by path, normalized, split.
  Supplied text is ingested the same way with no filesystem access. Ingestion reads only
  the one path it is given: a directory, an absent path, an unsupported format, an
  oversized file or non-UTF-8 bytes are each refused with a specific error, and an empty
  file yields a valid source with zero chunks.
- Supplied text can be normalized deterministically (line endings, Unicode NFC, trailing
  whitespace, blank-line runs) so two formatting variants of one document produce one
  set of chunk identifiers. It preserves leading indentation and changes no words; it
  does not parse Markdown fences.
- Ingested documents can be collected into an in-memory `Corpus`: adding is idempotent
  (duplicate documents do not grow it), a chunk cannot be filed under a source that does
  not own it, and enumeration is deterministic regardless of insertion order.
- Chunks in a corpus can be ranked for a query by a deterministic lexical retriever
  (BM25): `build_lexical_index` then `LexicalRetriever.retrieve` returns ranked
  `RetrievalResult` records carrying a score, a rank and the matched terms. It matches
  shared words only — no embeddings, no model, no network — ties break by chunk
  identifier, and a query that matches nothing returns nothing rather than inventing a
  result.
- Chunks can also be ranked by **dense similarity** behind the same `Retriever` protocol:
  `build_dense_index` then `DenseRetriever.retrieve` embeds the query and every chunk through an
  `EmbeddingModel` boundary and ranks by cosine or dot similarity, returning `RetrievalResult`
  records tagged `dense` with no invented matched terms (ADR-0023). Its only embedding is
  `FixtureEmbeddingModel`, a deterministic hashed bag-of-tokens double declared `is_semantic=False`
  — it exercises the boundary and reproduces exactly, but it is not semantic and a dense result from
  it means token overlap under a different metric, not understanding.
- Chunks can be ranked by **hybrid fusion**: `HybridRetriever` composes the lexical and dense
  retrievers with transparent reciprocal-rank fusion, returning one ranking tagged `hybrid` where each
  result records the lexical and dense ranks/scores that produced it (`HybridProvenance`, ADR-0024).
  It is deterministic and offline; over the fixture embedding it re-ranks token overlap, so it
  demonstrates the fusion mechanism, not any semantic advantage.
- A query against a corpus can be run through `RetrievalService`, which ranks chunks,
  records the retriever's score onto the pack's chunks, and assembles a valid
  `EvidencePack` with its sources; `ConversationManager.send(evidence=...)` can now be
  handed a pack that something actually produced. An unmatched query gives an empty pack,
  never fabricated evidence.
- `python -m chakaso retrieve --query ... --file ...` runs the whole local pipeline from
  the command line: it ingests the named files, retrieves, and prints ranked evidence with
  its provenance. It reads only the files given, touches no network and generates no
  answer; an empty retrieval says so. `--source src_…` (repeatable) restricts the query to
  named sources; an identifier that is malformed or not among the ingested documents is
  refused with a clear error rather than filtering silently to nothing.
- `python -m chakaso sources list|show` and `python -m chakaso evidence show` inspect the
  in-memory corpus built from the `--file` documents a caller passes: source inventory with
  kind, reference and chunk count; one source and its chunks (`sources show --text` prints
  the bodies); and one chunk with its source. There is **no durable source index** — a source
  or chunk appears only while its document is given, and each command says so rather than
  implying a persistent store. Identifiers are validated before lookup, never normalised into a
  different object. `--json` keeps the exact stored bytes; the human-readable output renders
  untrusted document text inert so a hostile file cannot emit terminal-control sequences.
- `python -m chakaso benchmark` runs the retrieval development benchmark end to end from the
  command line and prints its report (text, or `--json` for a deterministic machine-readable
  report). It scores retrieval over the synthetic fixtures, labels itself a development
  instrument, and generates no answer.
- A web source acquired by the opt-in fetcher can be turned into evidence:
  `ingest_acquired` decodes the bytes, parses HTML into text with headings via a narrow
  reader (not a browser), normalizes and chunks it into the same records a local file
  produces. Fetched text is stored as data and is never an instruction or a source
  identity (ADR-0003); a `CachingFetcher` avoids refetching a canonical URL.
- A retrieval development benchmark runs end to end (`chakaso.benchmark`): a versioned,
  hand-built synthetic corpus scored by `RetrievalBenchmarkRunner` into recall@k /
  precision@k / MRR / forbidden-hit / false-retrieval metrics, reported as text or
  deterministic JSON that labels itself a development instrument. It measures retrieval
  only; a pinned content fingerprint regresses any unintended change to the fixtures.
- A grounded-answer evaluation workload runs end to end (`chakaso benchmark grounded`, ADR-0031 /
  P27): a versioned, **self-authored, Apache-2.0, human-inspectable** set of grounded-answer cases
  (each a question, acceptable and unacceptable evidence by passage label resolved to content-derived
  `ChunkId`s, required facts, prohibited claims, an expected disposition, a rationale, a provenance
  record and a development/held-out split), scored by `GroundedEvaluationRunner` through the real
  `RetrievalService` and `evaluate_answer` over an injected answer provider. It reports retrieval and
  answer dimensions separately (recall@k / precision@k / MRR / forbidden hits / false retrievals;
  evidence coverage / citation validity / unsupported-claim / required-fact coverage /
  prohibited-claim / appropriate-abstention / grounded-answer rates), classifies retrieval vs
  generation vs evaluation failures distinctly, and its text and `--json` reports label themselves a
  development instrument stating whether the provider was an oracle. The `--split heldout` path
  reports a number on cases that never influenced selection. **It measures the harness and retrieval,
  not answer capability** — the reference provider is an oracle (not a model) and the runtime still
  has no model that answers (K-001).
- An answer can be decomposed into claims (`chakaso.claims`): a `ClaimExtractor` builds
  immutable claims from a supplied decomposition or a documented sentence heuristic, each with
  a stable content-derived identifier and an evaluation status that means "the supplied
  evidence supports this", never "this is true" (ADR-0014). No language model is involved.
- A claim's citations can be validated structurally (`chakaso.citation`): a reference to a
  chunk that was supplied is *valid*, one outside the pack is *unknown*, one present but
  outside a case's expected evidence is *irrelevant*, and a required claim that cites nothing
  valid is *uncited*; precision/recall count these without claiming a source proves a claim.
- Grounding turns those citations into a per-claim status (`chakaso.grounding`): the structural
  evaluator marks supported / unsupported / not_evaluated and cannot invent a contradiction,
  while a manual evaluator is the only way *contradicted* or *uncertain* appear; a
  `Contradiction` records the disagreement without naming a winner, and precedence is a
  caller-supplied hook, never an automatic ranking (ADR-0015).
- `evaluate_answer` combines the citation and grounding results into one view that keeps the
  dimensions separate — citation precision, evidence coverage (the grounded-claim support
  rate), grounding status and contradictions — and deliberately reports no single merged
  quality score. Claims and evidence are supplied by a caller or fixture, not generated.
- An answer's claims can be reassessed against evidence and the outcome decided and recorded
  (`chakaso.correction`): `decide_claim` / `decide_answer` turn prior-vs-now statuses into a
  per-claim disposition and an answer-level decision under a fixed, written rule (ADR-0016) — a
  contradiction outranks everything and nothing corrects for recency or source order;
  `record_reassessment` fixes the outcome into an immutable, content-identified
  `CorrectionRecord` that supersedes an earlier answer; `correction_metrics` reports success,
  unjustified-persistence and unnecessary-revision rates over a caller-labelled set. With no
  model, nothing generates revised wording, and no turn triggers reassessment by itself.
- An answer can be recorded as a durable-by-design `AnswerRecord` and looked up: `chakaso.answers`
  gives a per-event `AnswerId` (not a content hash, ADR-0017), an immutable record that references
  the turn, model, evidence, claims, evaluation and a `correction_of` link, and an `AnswerStore`
  whose in-memory implementation is append-only and refuses to overwrite a saved answer or to link
  a correction to a missing or cross-conversation answer (ADR-0018). A second backend,
  `SQLiteAnswerStore`, persists the same history to a local SQLite file — an explicit schema version,
  transactional all-or-nothing appends, strict-read integrity checks, and a test proving it survives a
  process restart (ADR-0021). It is opt-in, so nothing is written to disk by default, and a stored
  answer's evaluation is recomputed rather than persisted.
- A completed turn can be persisted atomically: given a store and a claim extractor,
  `ConversationManager.send` builds and saves the `AnswerRecord` *before* adopting the new
  conversation, so a persistence failure aborts the turn and leaves the conversation unchanged
  (ADR-0008 extended to the record). Without a store the turn behaves exactly as before.
- Reassessment is an application operation over a *stored* answer: `reassess_stored_answer` /
  `reassess_and_record` take an `AnswerId` and new evidence, re-ground the recorded claims, and
  return a decision and a `CorrectionRecord` linked to the prior. The follow-up boundary is
  identifier-addressed — no natural-language reference resolver is pretended. Since ADR-0029 the
  runtime composes it into a conversation: `chakaso chat` reads a follow-up for an explicit `ans_…`
  reference through a deterministic trigger and, on exactly one valid target, re-grounds the named
  answer against its standing evidence plus whatever the follow-up retrieves (a read-only pass that
  runs no model and records nothing), then prints the decision and states plainly that no revised
  wording was produced because there is no model and the original answer is untouched. A named-but-
  unknown target is refused (`UnknownAnswerError`) and a follow-up naming two distinct answers is
  refused as ambiguous (`AmbiguousReassessmentTargetError`); a follow-up that names nothing is an
  ordinary conversational turn.
- A semantic grounding *boundary* exists (`SemanticJudge` / `SemanticGroundingEvaluator`,
  ADR-0019) and composes into answer evaluation and reassess without changing their signatures, so
  grounding stays a separate dimension from citation. Its verdict now carries the evaluator's name
  **and version** (so a change of judge is visible in provenance), and an evaluator that fails or
  abstains raises `SemanticJudgeError`, which the adapter records as *not evaluated* — never as
  support (ADR-0027). Its only implementation remains a caller-supplied `FixtureSemanticJudge`; it
  names no winner in a conflict and there is no real semantic judge, as `describe_semantic_capability()`
  and `chakaso capabilities` report. A versioned synthetic semantic-evaluation dataset and a
  deterministic scorer exist (`chakaso.evaluation.semantic_benchmark`, `chakaso benchmark semantic`)
  as a development instrument measuring the harness — the fixture's perfect score is structure-replay,
  never semantic capability.
- A correction development benchmark runs (`chakaso.benchmark.correction`): synthetic cases whose
  expected decision (retain / correct / qualify / needs_review / abstain) the written rule is
  checked against, scored per case and in aggregate, reported as deterministic text/JSON that labels
  itself a development instrument, with a pinned-fingerprint regression.
- Reproducible experiments (`chakaso.experiments`): `run_experiment` drives a development benchmark
  into a content-fingerprinted `ExperimentResult` whose `result_id` ignores the timestamp and host;
  `compare_results` gives a deterministic regression baseline that refuses incompatible benchmark or
  evaluator versions. `chakaso benchmark` and `chakaso experiment run` expose these from the CLI.
- The durable store is configurable and inspectable: `config.storage` carries the backend
  (`memory` default, or `sqlite`), the database path and the SQLite journal mode, validated by the
  existing typed schema (ADR-0006, ADR-0021). `chakaso storage check --path ...` reports a store's
  schema version and integrity read-only; `chakaso storage migrate --path ...` creates or confirms
  its schema. Local, offline, and nothing is created or changed unless a real path is given.
- `python -m chakaso capabilities` reports, read-only and offline, what the resolved configuration
  selects: the model adapter and whether it is a development double, the retrieval strategy and
  limits, and the answer-store backend (with its path). It builds only the model to read its own
  metadata — it opens no store and reads no files — so inspecting capabilities never creates a
  database. `--json` gives a machine-readable report.
- `python -m chakaso answers list|show|lineage` inspects the persisted answer history from the
  configured durable store (ADR-0021): list recorded answers with their provenance, show one by
  `ans_…` identifier, or walk a correction chain oldest-first. It is read-only (`initialize=False`,
  no journal write) and honest about the in-memory default — which persists nothing across
  processes, so there is nothing to inspect unless `[storage]` selects `sqlite` with a real file.
  `answers show` now also reports the turn's **historical evaluation provenance** (ADR-0028) — the
  citation counts, per-claim structural-grounding statuses, the evaluator name and version, and the
  unresolved/malformed references in the answer text — explicitly labelled *recorded at the turn,
  not recomputed on read*; `--json` carries the exact stored values while the human view renders any
  untrusted string terminal-safe. It keeps the dimensions separate and states that `is_grounded` and
  `evidence_coverage` are structural, never a truth verdict. It also states that an answer's evidence
  references are **identifiers only** — the durable store does not retain the cited content, which
  lived in the ephemeral in-memory corpus and is not re-readable from the store.
- CI runs all of the above on three Python versions, with no secrets and no network
  access to a model provider.
- Untrusted text (retrieved evidence, source titles/references, model replies) is rendered
  inert on the human-readable CLI paths: control characters and bidirectional overrides are
  replaced with visible escapes by `chakaso.core.safe_for_terminal` before they reach a
  terminal, so the application does not emit terminal-control sequences from hostile content.
  `--json` output is not passed through it — the serializer keeps the exact bytes. This is a
  display-boundary guarantee, not a claim a model resists prompt injection.

**The runtime's default model is still a development double.** Three implementations sit behind the model
boundary: `deterministic` (declared as a double in its own metadata, and the default in `configs/default.toml`),
`trained_char` behind `[train]`, and `subword_transformer` behind `[nn]`, the last two loaded by
`chakaso.models.load_model(path)`. Neither trained adapter is ever a default, neither falls back to the double,
and both generate text that loops and means nothing — so a conversation can still be held, but nothing
intelligent is produced by it, nothing is retrieved unless a caller supplies evidence, and no citation resolves
on its own. A shell that replies fluently invites the wrong conclusion, so `chat` says what it is before it says
anything else. Training a toy model is not the same as the product having a useful language model, and this file
keeps those apart.

## What is tested

| Area | Coverage |
| --- | --- |
| Package installation | Version shape, distribution metadata agreement, console script entry point, `py.typed` |
| CLI | Version, help, unknown command, `info`, `config show` including failure paths, `capabilities` (model/strategy/storage report, JSON, unknown-adapter failure), the retrieval-aware `chat` (grounding over `--file`, `--no-retrieval`, `--strategy`/`--top-k` overrides, durable-store recording, missing-file and bad-top-k failure), `retrieve` (ranked output, `--top-k`, missing-file and unsupported-format failure, `--source` scoping and refusal of an absent/malformed source), `sources list|show` and `evidence show` (inventory, `--json`, empty-corpus honesty, `--text`, malformed and unknown identifiers, hostile document text rendered inert while `--json` keeps exact bytes), `answers list|show|lineage` (memory and absent-file inspection say there is nothing to read, a chat-written durable record is listed/shown/walked, malformed and unknown identifiers fail), and `storage check`/`migrate` (path resolution, absent file, healthy report, non-store and newer-schema refusal) |
| Configuration | Defaults, file layering and precedence, provenance, unknown keys, wrong types, boolean-vs-integer, ranges, name pattern, missing file, directory, invalid TOML, array values, immutability, schema/dataclass agreement, shipped file vs built-in defaults, and the `storage` section (defaults write nothing, backend/journal-mode patterns rejected) |
| Identifiers and hashing | Digest agreement with `hashlib`, UTF-8 handling, truncation bounds, part-separator ambiguity, derivation determinism, deduplication, content-change distinction, position and text sensitivity, malformed identifier rejection, ordering and hashing |
| Model boundary | The inherited contract suite (metadata, provenance of results, repeatability at zero temperature, empty-request rejection, length ceiling, unsupported-capability failures, declared capabilities being implemented), plus capability reconciliation, parameter validation, registry failure paths and the double's documented behaviour |
| Evidence | Canonicalization idempotence and non-merging, tracking-parameter removal, scheme and credential refusal, IPv6 handling, record immutability, naive-timestamp rejection, content-hash validation, change detection, pack validation, and citation resolution including fabricated and malformed references |
| Conversation manager | Construction and context bounds, dependency injection through the model boundary, first and follow-up turns, context projection limits, previous state preserved, failures leaving state unchanged for the next turn, model errors propagating untranslated, clock regressions, evidence and citation provenance per turn, evidence not leaking between turns, and end-to-end wiring against the deterministic double |
| Answers and durable storage | Answer identity and record invariants, the serialization codec (round-trip, evaluation-not-persisted, malformed-document rejection), the historical `evaluation_provenance` snapshot (round-trip, backward-compatible decode to `None` for pre-provenance documents, corrupt-count/non-object rejection, unknown evaluator identity stays visible), the append-only invariants run over **both** backends (in-memory and SQLite conformance, including provenance surviving save/read identically on both), and the SQLite store's restart durability (including a separate-process write), transaction rollback, schema/version refusal, and on-disk corruption detection. The `answers show`/`list` CLI reports the historical provenance (human + `--json`) and renders it terminal-safe against control characters embedded in a persisted evaluator name or answer text |
| Query planning | Mode/retrieval-flag consistency and plan construction invariants (reuse needs sources, a retrieving plan needs a non-empty query, every plan explains itself), meaning-preserving normalization (whitespace/Unicode/trailing-punctuation, idempotent, total, interior punctuation kept), the deterministic rules over a conversational sequence (greeting → none, question → fresh, follow-up → reuse prior sources, topic change → no stale reuse), unbacked-mode refusal, and protocol conformance |
| Dense retrieval | The fixture embedding's honest metadata (`is_semantic=False`, batch order, determinism, unit-length, zero-vector empty text), vector/metadata validation, index invariants (uniform dimension, no duplicate chunk, empty index), and the dense retriever: `dense` strategy tagging with empty matched terms, ranking/determinism, `source_ids` filter, zero-query and empty-index returning nothing, dimension-mismatch rejection, and `Retriever`-protocol conformance |
| Hybrid retrieval | Reciprocal-rank fusion of the lexical and dense retrievers: `hybrid` strategy tagging with full per-component provenance (both ranks when a chunk appears in both, `None` for the component that missed it — never fabricated), exact RRF score arithmetic, weight-driven favoring, `candidate_k` pooling, `source_ids` pass-through, determinism, invalid-config refusal, and `Retriever`-protocol conformance |
| Conversation runtime | A grounded turn through the real pipeline: a greeting retrieves nothing but still records, a knowledge turn retrieves and records its evidence with the planner decision + retrieval strategy on the answer, a follow-up reuses prior sources, a topic change does not, dense/hybrid flow through, an unwired mode or bad top-k is refused at construction, a retriever failure leaves the conversation and store untouched, and the evidence-context renderer emits ids + reference + text (empty pack → nothing) |
| Application composition | `chakaso.app` turns typed configuration into a running system: the built-in config wires the runtime over the in-memory store; the configured store is used and never silently replaced; `sqlite` with no path is refused rather than downgraded; changing `strategy`/`top_k`/`enabled` changes what the assembled application actually does on a turn; a durable-backed answer survives closing and reopening the store; corpus building reads only named files and bounds their size; `close()` is idempotent |
| End-to-end & security | The whole flow as integration: a grounded turn persists to the durable SQLite store and survives a reopen (substance kept, evaluation recomputed), a `correction_of` lineage survives a restart, a failing save aborts the turn and leaves the conversation unchanged, and untrusted retrieved text stays data with a never-supplied identifier resolving to nothing; the no-network import guard covers the planning and runtime packages |
| Training and the inference adapter | Dependency-free: corpus provenance, deterministic character vocabulary (codepoint ordering, unknown-id handling, fingerprint), leak-free split (determinism, unit disjointness, a non-tautological anti-leakage invariant with a vacuous-pass guard, window padding), `TrainingConfig` validation, uniform/unigram baseline arithmetic. Numpy-gated (`[train]`): two analytically-known forward losses, gradient shapes/finiteness, **central-difference verification of every parameter scalar**, Adam updates and loss reduction, seeded reproducibility, checkpoint bit-for-bit round-trip and corruption/incompatibility/vocabulary-mismatch refusals, held-out evaluation matching the loop, the E2601 run being deterministic and beating both baselines with its overfitting reported; the `trained_char` adapter inherits the full shared `LanguageModel` contract over a real checkpoint, is greedy-deterministic, declares itself not-the-double, and refuses empty/missing/malformed checkpoints without falling back. The dependency policy (empty base deps, numpy only in `[train]`, bounded for the 3.11 floor) is a hygiene test |
| Repository invariants | Private pack never tracked, `.gitignore` rule present, no secret-shaped files, no tracked file over 1 MiB, no commercial provider dependency, base install declares no runtime dependency and numpy is only in `[train]` bounded for the Python floor, ADR numbering and indexing, documentation links resolve |

## What is experimental

The semantic grounding boundary (ADR-0019) and the experiment/comparison layer (ADR-0020) are
new research scaffolding: implemented, typed and tested, but with only a fixture semantic judge and
no validated real-workload use. The correction development benchmark scores a decision rule over
synthetic cases, not measured capability. None of these is a claim that the approach works on real
data — that is K-001, and it stands. The code that exists still does one small thing each. The
dense retrieval boundary (ADR-0023) is the same kind of scaffolding: a real retriever and an exact
index, but over a non-semantic fixture embedding, so it proves the shape, not any dense quality.
The training layer (`chakaso.training`, ADR-0030/0034/0035) is experimental in a stronger sense: it trains
and measures *real* models — E2601's 984-parameter character MLP over a 344-token synthetic corpus, and
E2605's 643,840-parameter subword Transformer over the repository's pinned 780 KB of prose — and neither is
wired into the runtime. Both prove the learning loop works and are honest about their scale; neither
establishes anything useful. The `[nn]` path is experimental in a second, narrower way: its gradients are
autograd cross-checked against hand-computed losses and verified by *sampled* finite differences, a weaker
guarantee than the character model's every-scalar check. That gap is documented rather than hidden, and it is
now at least checked where it runs: a CI job does install `torch` (the `model path` tier, green on the
runner), which the three tiers shipped on 2026-10-22 made true for the first time. Document-boundary
attention masking ([ADR-0040](../decisions/ADR-0040-document-boundary-attention-masking.md)) is implemented
and tested — a token cannot attend into a previous packed document — but **unmeasured** against an unmasked
arm; it is off by default, decoder-only, and no benefit is claimed.

## What is not implemented

- A full document processor: PDF, robust main-content extraction and boilerplate
  removal. The HTML reader is narrow and is not a browser — it runs no scripts, applies no
  CSS and strips no ads.
- The retrieval-aware runtime is wired into `chakaso chat` through the composition root
  (`chakaso.app`, ADR-0025/ADR-0026), but nothing yet decides *which* URLs to fetch — the fetcher is
  only ever handed an explicit URL, and the CLI corpus comes only from `--file` documents a caller
  names. There is no durable source index: the corpus is rebuilt in memory each run.
- Dense embeddings, a real semantic embedding model, an approximate vector index and reranking:
  a dense *boundary* and an exact in-memory index exist over a deterministic non-semantic fixture
  embedding (ADR-0023), but there is no genuine embedding model, no approximate (FAISS-like) index,
  and no reranking
- A real semantic judge. A semantic grounding *boundary* exists (`chakaso.grounding`, ADR-0019)
  but its only implementation replays caller-supplied relations; nothing decides automatically that
  evidence proves or contradicts a claim. Whether a cited source actually *proves* a claim — and
  automatic contradiction or uncertainty detection — does not exist.
- An automatic correction loop and a revised answer. Reassessment is an application operation
  over a stored answer, there is a correction development benchmark, and since ADR-0029 a follow-up
  that *explicitly names* a stored answer composes into a reassessment through the runtime. But
  nothing decides on its own that a turn needs reassessing (the trigger fires only on an explicit
  `ans_…` reference, never a guessed one), a vague reference like "my last answer" is not resolved,
  and nothing generates revised prose (the model in that path is a development double). An answer can be
  persisted durably
  (ADR-0021), but that is a store a caller selects, not an automatic correction.
- A general evaluation harness and external model benchmarks. Retrieval and correction development
  benchmarks, metric functions, and structural claim/citation/grounding/answer evaluation exist, and model
  metrics are now measured too (held-out loss, perplexity, bits per character and token accuracy against
  uniform/unigram baselines — E2605 through E2608, including licensed external prose since E2607). What does not
  exist is any *external* benchmark, a workload that is not this project's own writing, or a comparison against
  another project's model: the corpora are pinned and licensed but self-selected, the harness numbers are over
  synthetic fixtures that check structure rather than meaning, and no number here was produced by asking a model
  a question anybody needed answered.
- Training and model code *beyond the measured scale*: `chakaso.training` has two tokenizers (character
  and learned byte-pair subword), three pinned corpora with a content-pinned manifest each, a checksummed corpus
  snapshot that can be recovered from the revision that pinned it, a document-level split, sequence packing, a
  character MLP and two decoder-causal Transformer families, a full-batch and a mini-batch loop with warmup,
  clipping, cosine decay to a stated floor, gradient accumulation over an effective batch size, early stopping
  and resume, two checkpoint schemas, and a release contract — and E2605 measured them end to end on the
  repository's own 780 KB of text, E2606 across five seeds, E2607 on an external licensed corpus, E2608 with
  both arms using accumulation (arm B at 32 × 128 × 2 = 8,192 positions per step). What is *not* built or not
  yet exercised: **a measured run that resumed** — the mechanism is built, and since 2026-11-05 a seed study
  discovers and continues an interrupted seed's own checkpoint automatically (ADR-0053), with the equivalence to
  an uninterrupted run tested through the file rather than by handing state over in memory, but E2608's record
  still stands as the fact that no arm reported `resumed_from_step`; distributed or GPU execution, a second
  subword algorithm to compare segmentation against, and any model at a scale where a number could be called
  capability.
- A *useful* inference model, and published model weights: none. Three adapters exist behind the boundary —
  `chakaso.models.deterministic` (the double, and the default), `chakaso.models.trainedchar` (an E2601-class
  character checkpoint, behind `[train]`) and `chakaso.models.nntransformer` (both Transformer-family schemas,
  behind `[nn]`, loaded by `chakaso.models.load_model`) — and the trained ones generate text that repeats
  phrases, hits its token bound and means nothing. None is ever the default; no checkpoint is committed (each is
  reproducible from seed, config and the pinned manifest, and recorded by checksum); there is no pretrained or
  provider-backed adapter at all. Decoding does have nucleus (`top_p`), top-k, temperature, a seed, stop
  sequences and stop-token ids, repeat penalty, and a key/value cache that makes stepped decoding the same
  computation as a full forward pass — what is *not* built is beam search or any other multi-hypothesis
  decoding, a tokenizer with normalization options beyond the named pre-tokenizer, or any model that produces a
  useful grounded answer.
- Automatic persistence of correction records and experiment results. Answer history can now be
  persisted durably to SQLite (ADR-0021), but a `CorrectionRecord` or an `ExperimentResult` is still
  only serializable — the runtime does not write it to disk unless a caller wires it to a store.

## Decisions made

| Record | Decision |
| --- | --- |
| ADR-0001 | No required commercial inference or search dependency at runtime |
| ADR-0002 | Application code depends on a language-model boundary, not a model |
| ADR-0003 | The retrieval layer owns evidence identifiers; the model only references them |
| ADR-0004 | Apache-2.0 for code; weights and datasets need their own policy before release |
| ADR-0005 | `src` layout, with training code as a module inside one distribution |
| ADR-0006 | TOML configuration parsed with the standard library, read-only |
| ADR-0007 | Evidence identifiers are derived from content and the canonical URL, not assigned at random |
| ADR-0008 | A turn either completes or the conversation is unchanged |
| ADR-0009 | A reference the model was not given is recorded, not fatal |
| ADR-0010 | Chunks are section-bounded and do not overlap |
| ADR-0011 | Source identity is a typed reference, not a URL |
| ADR-0012 | The fetcher is an optional, explicitly-bounded adapter |
| ADR-0013 | Benchmark cases have a stable identity and a content-derived version |
| ADR-0014 | A claim is a first-class, content-identified unit; status is evaluation, not truth |
| ADR-0015 | Grounding is a boundary; structural evaluation never claims semantic support |
| ADR-0016 | The correction decision is an explicit, evidence-driven rule |
| ADR-0017 | Answer identity is a per-event identifier, not a content hash |
| ADR-0018 | Answer persistence is an append-only store boundary, in-memory for now |
| ADR-0019 | Semantic grounding is a boundary with only a fixture implementation today |
| ADR-0020 | Experiments are content-fingerprinted, environment-separated research artifacts |
| ADR-0021 | Durable answer storage is a SQLite backend behind the existing store boundary |
| ADR-0022 | Query planning is a deterministic decision boundary, not a model |
| ADR-0023 | Dense retrieval is an embedding boundary with an exact index; the only embedding is a non-semantic double |
| ADR-0024 | Hybrid retrieval fuses lexical and dense results by reciprocal rank fusion |
| ADR-0025 | The retrieval-aware conversation runtime is a thin coordinator, not a monolith |
| ADR-0026 | The application composition root is a thin, injectable layer separate from the runtime |
| ADR-0027 | The semantic-evaluation contract carries evaluator version and an explicit error outcome; no real evaluator is simulated |
| ADR-0028 | An answer persists the historical evaluation it reached; the live view stays recomputed |
| ADR-0029 | Reassessment is triggered by an explicit identifier and composed at the application root |
| ADR-0030 | A minimal, optional numerical dependency (numpy in a `[train]` extra) gates any from-scratch training |
| ADR-0031 | The grounded-answer evaluation workload is self-authored, provenance-bearing data |
| ADR-0032 | Evidence sufficiency is a deterministic, corpus-statistical decision at the retrieval boundary |
| ADR-0033 | The product is a trained model; the Python library is the primary interface and the CLI a secondary developer utility |
| ADR-0034 | `torch` is admitted as a separate optional `[nn]` extra for the model path only, confined to named modules |
| ADR-0035 | A Transformer checkpoint is one checksummed, self-describing file carrying its tokenizer, with usable and resumable kinds separated |
| ADR-0036 | A measured corpus stays re-trainable: a run reads a checksum-verified snapshot recovered from the revision that pinned it, never the working tree |
| ADR-0037 | The reference model is a rotary decoder sized by measured throughput, compared at a matched token budget, with its own checkpoint schema beside ADR-0035's |
| ADR-0038 | Local model serving is standard-library HTTP, bound to loopback by default, and refuses the development double and any field it cannot honour |
| ADR-0039 | A model release is gated at three levels — artifact contract, reproducible integration, useful behaviour — the level is awarded on evidence in the model card, and passing a lower level never implies the next |
| ADR-0040 | Document-boundary attention masking is an opt-in training option, off by default until a controlled experiment measures it |
| ADR-0041 | The next training target is a general base with a technical mixture; the next unit is an equal-token data experiment, not an architecture change |

Two process facts are recorded outside the ADR series because they are repository
history rather than architecture:

- The repository history was restarted from an empty tree; the previous head is
  preserved as tag `archive/bootstrap-attempt-1`
  ([`../internal/engineering/repository-history.md`](../internal/engineering/repository-history.md)).
- The private planning pack lives in `docs/*.docx`, is git-ignored, and is never
  committed.

## Known gaps and risks

See [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md). K-001 still stands and is the important
one: nothing in this repository has been executed against a real workload. The model
path is now measured on real text — E2605/E2606 on this repository's own documentation, E2607 and E2608 on
licensed public-domain prose — but a workload means a grounded question answered by a model and checked, and no
turn here has ever done that. K-009 closed on 2026-10-22: the `[train]` and `[nn]` tiers are CI jobs now, read
back green from GitHub's runners, and the two defects they found on the way — a Windows-only attribute and an
assertion finer than float32 — are the evidence that the gap was worth closing rather than just documenting.

The 2026-10-24 audit of every document against the code added nine entries, and they are of the same kind
the project keeps failing to prevent: a claim that had outlived its truth.
[K-011](KNOWN_ISSUES.md) is that `docs/architecture.md` asserted each of six dependency-direction rules was
enforced by a test when four were not (three gained tests in the same commit; the fourth, model-versus-harness
metric reporting, has no mechanical enforcer and now says so). [K-012](KNOWN_ISSUES.md) is that the
model-facing evidence rendering carries no version label although design rule 6 exists to make prompt changes
attributable. K-013 is that counts — records, corpora, commands, source files, tests — are copied into six
documents and drift on the next commit, which is how "seven experiment records" and "12 commands" ended up in a
README beside eight records and thirteen commands. K-014 is that this arc delivered straight to `main` while
`docs/agent/CONVENTIONS.md` still says an interface change goes on a branch and through a pull request, so
either the rule or the practice is wrong and one of them has to be written down. K-015 is that a loaded release
reports the adapter's `model_id` where its own contract says `chakaso-base` — found alongside a false
data-provenance claim in `display_name`, which was fixed the same day rather than filed. K-016 is that
`chakaso model serve` is the one lifecycle action no test runs as a command and no CI job starts. K-017 is that
half the measured records commit no machine-readable evidence, so their arithmetic cannot be re-derived without
the git-ignored tree. K-018 is the `--samples-per-prompt` misnomer, which counts tokens. K-019 is that the
release directory ships a `software` block with dependency versions and no field for the code that trained the
weights, while its `model_version` (`0.1.0`) is a different series from the package's (`0.1.0.dev0`).

The 2026-10-29 pass added [K-020](KNOWN_ISSUES.md) and [K-021](KNOWN_ISSUES.md) from E2610's quality work and
[K-022](KNOWN_ISSUES.md) from the data review. E2611 answered part of the architecture question E2608 left
open — the capacity- and context-matched decoder is 0.0966 bits per character lower, so the gap was not scale
alone — and that is recorded as a result, not as an issue.

## Next step

Retrieval, the retrieval and correction development benchmarks, the claim / citation / grounding /
answer-evaluation primitives, the correction decision rule with an application-level reassessment
over stored answers, an answer store wired atomically into a turn — in-memory and, since ADR-0021, a
durable SQLite backend that survives a restart — a deterministic query planner that decides per turn
whether and how to retrieve (ADR-0022), a fixture-only semantic grounding boundary, and reproducible
experiment records with a deterministic regression baseline, and a retrieval-aware runtime composing
planner → retrieval → model → record → store (ADR-0025) are all built and tested. The measured
strategy comparison (E-001) and the end-to-end/restart integration and security demonstration are done.
Source and evidence inspection from the CLI over the in-memory corpus, source-scoped retrieval,
adversarial terminal-safety of untrusted content, answer-provenance enrichment (ADR-0028) and a
triggered, explicitly-composed reassessment (ADR-0029) are all also built and tested — the two items
this section previously listed as "next" are now shipped.

**P23 (ADR-0030) and P24 (the experiment) are now complete.** ADR-0030 admitted `numpy` as a single
optional `[train]` extra with hand-derived, finite-difference-verified gradients, keeping it out of the
base install and the core CI matrix. `chakaso.training` then built the pipeline and **E2601 produced the
project's first genuinely measured result**: a 984-parameter character model trained from random
initialization whose held-out next-character cross-entropy (best 1.6650 nats, final 2.4946) beats both
the uniform (3.3322) and unigram (3.0531) baselines — recorded honestly with the measured overfitting.
Full record: [`../../experiments/E2601/record.md`](../../experiments/E2601/record.md).

**P25 is now complete:** an optional `trained_char` adapter (`chakaso.models.trainedchar`) loads an
E2601-class checkpoint behind the `LanguageModel` boundary — rebuilding the checkpoint's own vocabulary,
generating greedily within `max_new_tokens`, declaring `development_double=False` with a real `TOKENIZE`
capability, and failing explicitly (never falling back to the double) when the path, the dependency, or
the checkpoint is missing or corrupt. It is selected only through `model.adapter`/`checkpoint_path`, is
imported lazily so the base install and `import chakaso.models` stay numpy-free, and satisfies the same
inherited contract as every other adapter. The model behind it is a tiny toy that generates incoherent
text; its value is a real training-and-inference path, not usefulness — stated plainly.

**P27 is now complete:** `chakaso.benchmark` grew a grounded-answer evaluation sub-module (ADR-0031) —
a provenance-bearing `GroundedCase`/`GroundedSource` schema, a `GroundedDataset` that refuses dangling
evidence, duplicate cases and development/held-out split leakage, a strict loader, a **self-authored
Apache-2.0** workload (`ga-kestrel-library`, 13 passages / 14 cases, pinned fingerprint
`d2d2ee00d117b88a`), an evaluation runner over the real retrieval + `evaluate_answer` boundaries with
per-stage failure classification, hand-checkable metric primitives over separate dimensions,
deterministic reports, and `chakaso benchmark grounded`. **E2603 ran it** and recorded honest numbers —
retrieval recall@k 0.8182 / MRR 0.8636 over all cases (held-out recall@k 1.0), zero stage failures, and
genuine negatives (3 forbidden hits, 3 false retrievals on abstention cases) that the separate
dimensions keep visible ([`../../experiments/E2603/record.md`](../../experiments/E2603/record.md)).
It is a development instrument over a self-authored workload; it evaluates the harness and retrieval,
not answer capability — there is still no model that produces a grounded answer.

**P28 is now complete:** E2603's measured false retrievals drove a deterministic evidence-sufficiency
decision (`chakaso.retrieval.sufficiency`, ADR-0032) layered additively over retrieval — the retriever still
returns top-k; a separate policy says whether the pack is adequate, judged by whether a retrieved chunk
shares a *discriminating* (non-function-word, low-document-frequency) query term, and it names the terms so
the verdict is inspectable. Measured by **E2604**: **100% sufficiency accuracy on the workload** (all three
unanswerable cases judged insufficient, **zero** answerable cases wrongly abstained — recall preserved),
with retrieval's own `false_retrievals`/`forbidden_hits` metrics and the runtime intentionally unchanged
([`../../experiments/E2604/record.md`](../../experiments/E2604/record.md)). It is honestly bounded: it holds
only over a narrow corpus-specific threshold band, is not a calibrated confidence, and does not close K-010.

**P30 and P31 are now complete, and they re-ordered the project.** [ADR-0033](../decisions/ADR-0033-model-centred-product-contract.md)
made the model the product and the Python library the primary interface; P30 then built the model path's data
layer with no new dependency at all (`training.manifest`, `data.split_text_units`, `training.subword`,
`training.packing`, `training.model_metrics` — all in the dependency-free CI matrix), and
[ADR-0034](../decisions/ADR-0034-optional-pytorch-model-extra.md) re-opened ADR-0030 on its own written
revisit conditions to admit `torch` as a separate `[nn]` extra, recording that the speed argument did not
survive measurement (1.16× on a same-shape matmul) and that the gradient guarantee became sampled rather than
exhaustive. P31 built `training.transformer`, `training.nn_training`,
`training.nn_checkpoint` ([ADR-0035](../decisions/ADR-0035-transformer-checkpoint-format.md)),
`training.nn_evaluation`, the `training.subword_experiment` driver, `models.load_model` and the
`subword_transformer` adapter, plus `chakaso experiment model` as a thin handler.

**E2605 produced the project's first Transformer measurement**
([`../../experiments/E2605/record.md`](../../experiments/E2605/record.md), record committed before the run):
on held-out documents of the pinned 71-document / 780,223-character corpus, **1.8657 bits per character**
(643,840 parameters; 2.6936 nats/token, perplexity 14.79, token accuracy 0.4501) against **3.1343** for
E2601's character architecture, 3.3224 for the unigram and 4.8010 for the uniform predictor of its own
identifier space. Early stopping selected step 1380 of a 2400-step budget and the un-stopped model was 0.1434
nats worse. Wall clock 513.6 s + 69.9 s + 13.2 s on CPU, Python 3.13.5, torch 2.13.0+cpu. The record also
documents its own correction: the pre-run text quoted a corpus figure (754,789 characters) that the run's
pinning superseded, and three committed generation samples that loop.

E2605's follow-up list is now executed, so the next unit is set by what its results left open. **E2606
measured five pre-declared seeds** — 1.8794 ± 0.0077 bits per character against 3.0937 ± 0.0267 for the
character architecture, every seed below both baselines, and the seed-7 run reproducing E2605 to the last
decimal with all 41 stored tensors equal. **E2607 measured the same protocol on externally licensed prose**
(three Project Gutenberg texts, 105 documents, 1,660,274 characters): 2.0176 ± 0.0118 against 3.2218 ±
0.0153, a gap of 1.2042 against 1.2143 internally, so the advantage is not a property of this repository's own
writing — while the generations on that corpus degenerate into repeated function words and words the corpus
does not contain.

The unit that paragraph named — the same external data at a budget that converges — **ran and did not
converge.** [E2608](../../experiments/E2608/record.md) trained both Transformer-family arms on 19,660,800
positions of a 919-document licensed corpus at one seed and one shared tokenizer: the 3,413,760-parameter
rotary decoder reached **1.6865** bits per character against **1.9043** for the 1,037,056-parameter transformer,
both under their baselines, and **both still selected step 2,400, the ceiling, with validation loss falling into
the last evaluation**. Its first hypothesis — that the cosine schedule was what truncated E2607 — failed as
declared, so the binding constraint is budget, capacity or data rather than the shape of the curve, and its
architecture comparison carries the confound the record states instead of pretending it away. The arm-A artifact
is what got released as `chakaso-base@0.1.0` at Level 2, with Level 3 withheld on its generation statistics.

So the next unit is set by what E2608 left open, updated by E2611:

1. **A converged run, or an honest statement that convergence is out of reach here.** E2611's smaller decoder
   also selected the 2,400-step ceiling with validation still falling, so the capacity match did not turn the
   curve. The measured engine supports experiment-level resume with a longer `max_steps` (recorded as
   `budget_extended_from`), but **no experiment has yet exercised resume**. Since 2026-11-05 a multi-seed study
   recovers an interrupted seed by itself rather than re-training it, which is what makes a three-times-budget
   study like [E2636](../../experiments/E2636/record.md) survivable across sessions — it does not make the run
   cheaper, only an interruption not fatal. The data experiment is the next
   honest attempt at a longer, more data-rich budget, not a promise of convergence.
2. **A capacity-matched or context-matched comparison — done by E2611.** At ~1M parameters and the same
   context, data, split, seed, batch budget and schedule, the decoder reached **1.8077** against the
   transformer's **1.9043**, a 0.0966-bit difference outside the declared band. About 44% of E2608's
   0.2178-bit gap survives the match; the bundle, not a single component, is the measured cause. The 3.4M
   decoder's own scale effect is still not separated from the 1M result.
3. **A spread on the decoder family (E2609).** One seed per arm at 1M, and the ± 0.0077 the transformer
   family carries has no decoder counterpart. This is now more useful than before: the 0.0966 gap needs a
   spread before it is quoted as a magnitude.
4. **A data and token experiment (ADR-0041).** The corpus is 6.72M identifiers, one register, seen ~4.2 times;
   the next unit is the equal-token prose-vs-technical mixture at the 3.4M decoder scale, preceded by corpus
   acquisition and whole-work splits. K-022 records the data ceiling.
5. **A workload.** K-001 is unchanged by all of it: no grounded question has been answered and checked by any
   model here, and the levels of ADR-0039 exist precisely so that a passing pipeline is not mistaken for one.

**The queue as it stands on 2026-11-04.** Items 2 and 3 above are done — E2614 measured the decoder family's five-seed
spread and E2630 repeated it for the space-prefixed tokenizer — and E2633 turned the held-out loss into a test rather
than a threshold. What is next, in the order the campaign left it:

1. **The H17 adoption decision — taken.** [ADR-0051](../decisions/ADR-0051-the-space-prefixed-pre-tokenizer-is-adopted-and-a-run-stops-inheriting-one.md)
   adopts the space-prefixed rule as the one a new fit uses when its caller names none, on E2630's five paired seeds and
   E2632's four refits. It landed with the two pieces of work that make the move non-silent: `LEGACY_DEFAULT_PRE_TOKENIZER`,
   which is what an artifact naming no rule *means* (the checkpoint format reads that constant when the key is absent, so
   a default moved without it would re-tokenise every released artifact — and writing the key unconditionally would have
   broken the byte-for-byte re-save ADR-0046 guarantees), and the protocol gate that refuses a run which fits a vocabulary
   without declaring its rule. What remains here is not tokenizer work: it is the first record that names the adopted rule
   in its own protocol and quotes E2630's measured deviation (0.001595) instead of inheriting a band from the rule it
   replaced.
2. **A capability instrument that can rank two independently trained arms.** E2629's Z-d is the failure to address: the
   probes tied the arms and inverted the ordering at a 0.108-bit loss gap. The next unit is more items on the arm pair
   E2633 already scored, with the item-set digests declared before scoring, not a new architecture.
3. **K-031's residue.** The archive mechanism exists and was checked on the real 430-source corpus; the 430-URL drift
   re-scan has not been run, and where an archive is kept is its owner's decision, not this repository's.
4. **K-001, unchanged by every one of the above.** No model here answers a grounded question and none produces useful
   text; the paired test measures how well a difference on held-out text is known, which is not a capability.

**P29** (calibrating the sufficiency policy) and **P32** (runtime consumption of that decision) stay deferred by [ADR-0033](../decisions/ADR-0033-model-centred-product-contract.md), and
nothing in E2606–E2608 changes their content: the trained checkpoints are loadable from Python and still
answer nothing grounded. A genuinely useful pretrained adapter (Option A of
[`../research/model-feasibility.md`](../research/model-feasibility.md)) and a real `SemanticJudge` remain
gated on their own dependency-feasibility decisions. All of it stays behind the existing boundaries. See
[`ACTIVE_TASK.md`](ACTIVE_TASK.md) for the definition of done and [`../roadmap.md`](../roadmap.md) for the
prioritized handoff phases.