# Executive Vim: A Benchmark for Stateful Execution and Internal Simulation

### Problem Statement

As LLMs take on roles as agents in complex workflows—using tools, executing multi-step plans, coordinating across subtasks—the cognitive demands on these models grow substantially. Performing well on isolated reasoning items or pattern-matched question answering is no longer sufficient. Agentic deployment requires models to simulate multiple candidate trajectories, plan across interdependent steps, track state in evolving contexts, and anticipate how each action alters the environment and interacts with competing objectives.

Benchmark design has not kept pace with these demands. Most existing evaluations conflate multiple failure modes into a single accuracy number, making it impossible to distinguish a model that fails because it cannot remember state from one that fails because it acts on prior knowledge rather than explicit instructions.

We introduce `Executive Vim`, a benchmark designed to address this gap. It measures a single foundational capability: 

> Can a model accurately simulate the execution of a sequence of operations over a mutable state?

### Task & benchmark construction

The task uses a Vim-like text editor simulation on a 2D character grid. The model is given an initial cursor position and a sequence of commands, and must simulate their execution to report the final cursor position as `(row, col)`. Ground truth is produced by a deterministic simulator, so evaluation is exact match.

Each prompt contains three parts: an instruction block, a set of few-shot examples, and a test instance. The few-shot examples demonstrate step-by-step execution, and the test instance presents a fresh grid, cursor, and command sequence. The prompt generator can optionally include rendered grid views, and can also inject no-op keys into the sequence for inhibitory-control testing.

Task parameters map directly to three components of executive function:

**Working Memory**: Sequence length (`n_combo`) and grid dimensions (`h_size`, `w_size`) jointly determine working memory load. Longer sequences require the model to maintain and update cursor state across more dependent operations. Larger grids expand the spatial extent of the representation. Edit operations further increase demand by requiring the model to update its internal world model when the grid itself changes.

**Inhibitory Control**: A subset of keys from the active vocabulary can be designated as `no-op`s. The model must suppress the prepotent response triggered by recognizing a familiar command and instead follow the task-specific rule.

**Cognitive Flexibility**: Tasks that include `edit` commands require the model to switch dynamically between three qualitatively distinct reasoning modes: movement, structural editing, and reversal (undo). This switching cost is the analogue of cognitive flexibility in the dual-task and task-switching literature.

### Dataset

| Column     | Type             | Meaning                                                           |
| ---------- | ---------------- | ----------------------------------------------------------------- |
| prompt     | string           | Full evaluation prompt shown to the model.                        |
| answer     | tuple (int, int) | Correct final cursor position.                                    |
| problem_id | string           | Unique identifier encoding task configuration.                    |
| h_size     | int              | Grid height.                                                      |
| w_size     | int              | Grid width.                                                       |
| n_combo    | int              | Command-sequence length.                                          |
| n_noops    | int              | Number of injected no-op keys.                                    |
| draw       | bool             | Whether the prompt includes a rendered grid.                      |
| edit       | bool             | Whether edit commands are enabled.                                |

The dataset is synthetically generated with controlled variation across key difficulty dimensions:
- Grid size (`h_size`, `w_size`): Spatial span of working memory
- Sequence length (`n_combo`): Temporal depth of working memory
- Edit operations (`edit`): Monitoring and updating of working memory
- No-op keys (`n_noops`): Inhibitory control and instruction adherence
- Rendering (`draw`): Representation format (visuospatial vs phonological)

### Technical details 

Task generation is fully parameterized. Sequence length, grid dimensions, edit mode, no-op injection, and rendering can each be fixed, ranged, or toggled (`True`/`False`/`None`) via `run_benchmark`. This enables both broad difficulty sweeps and tightly controlled evaluations that isolate specific components of executive function—working memory, cognitive flexibility, and inhibitory control.

For analysis, a logistic regression is fit over task parameters, yielding per-model coefficient profiles that decompose overall accuracy into contributions from each difficulty factor. This allows the benchmark to identify not only how well a model performs, but precisely where its execution process breaks down.

### Results, insights, and conclusions

Five models were evaluated on 300 tasks each: Gemini 2.5 Flash, Gemini 3 Flash, Gemini 3.1 Flash Lite, Claude Haiku 4.5, and GPT-5.4 Nano.

**Overall Accuracy**

| Model | Accuracy |
|---|---|
| Gemini 3 Flash | 71.0% |
| Gemini 2.5 Flash | 38.3% |
| Gemini 3.1 Flash Lite | 13.0% |
| Claude Haiku 4.5 | 9.7% |
| GPT-5.4 Nano | 6.3% |

The benchmark produces a clear gradient across models, confirming it discriminates meaningfully without saturating at either extreme.

**Sequence Length - The Universal Failure Axis**: Sequence length (`n_combo`) shows a significant negative effect on accuracy in every model with sufficient baseline performance to detect it, confirmed by bootstrap confidence intervals excluding zero. This is the most reliable finding across the evaluation: as the number of dependent steps grows, all models degrade, and the weaker models collapse almost entirely. This is direct evidence of working memory limits — models can execute short sequences reliably but lose the thread as the chain of dependent operations extends.

**No-Op Injection - Inhibitory Control Penalties**: For Gemini 3 Flash, Gemini 2.5 Flash, and Gemini 3.1 Flash Lite, the no-op coefficient is a significant negative predictor of correctness, with bootstrap CIs of [−0.68, −0.14], [−0.85, −0.13], and [−1.47, −0.22] respectively. In GPT-5.4 Nano and Haiku, the no-op signal is drowned out by baseline noise. These models fail so early that inhibitory control manipulations provide no additional diagnostic value.

**Edit Operations - Update Costs**: Gemini 3 Flash drops from 75% accuracy on clean sequences to 66% with edits enabled — a 9-percentage-point penalty that represents a genuine failure to update the world model through destructive environmental change. Gemini 2.5 Flash shows the same direction (41% → 36%). The weaker three models show no consistent edit-condition penalty, which reflects floor behavior rather than robustness.

**Grid Size - Visuospatial Complexity**: For Gemini 3 Flash, taller grids significantly increase difficulty (bootstrap 95% CI for `h_size`: [−0.65, −0.09]), while wider grids are mildly easier (`w_size`: [+0.12, +0.64]). This asymmetry is absent in all weaker models. Combined with the complete lack of benefit from visual grid rendering — accuracy remains essentially identical whether the grid is drawn or not (71% vs 71% for Gemini 3 Flash) — the pattern strongly suggests that the model’s internal state tracking is primarily symbolic and abstract rather than visuospatial.

#### Insights

The results reveal three qualitatively distinct failure profiles that collapse into the same undifferentiated number in any benchmark that does not control for them separately. 

- **Profile 1 - Capable with specific failure modes** (Gemini 3 Flash): Executes correctly across a wide range of difficulties but fails specifically when asked to ignore familiar-looking commands and when edits restructure the environment mid-sequence — precise inhibitory control and world-model updating failures, both distinct from a general execution breakdown. Gemini 2.5 Flash 
- **Profile 2 - Same failures at lower capacity** (Gemini 2.5 Flash): Shares the same failure pattern at lower overall capacity. 
- **Profile 3 - Working memory collapse** (Gemini 3.1 Flash Lite, Claude Haiku 4.5, GPT-5.4 Nano): Fail primarily due to inability to handle longer sequences.

These profiles imply different engineering challenges for real-world agent use. A Profile 1 model deployed as an agent, for instance, will fail when executing plans that require ignoring spurious environmental signals or when the environment changes state in ways that must be tracked, while a Profile 3 model will fail simply when tasks exceed its set working memory span. These are different engineering problems requiring different interventions, yet they are invisible to benchmarks that report only aggregate accuracy.

#### Conclusion

`Executive Vim` provides a controlled, decomposable evaluation of stateful mental simulation in LLMs. By mapping task parameters to specific executive function components and fitting logistic regression over results, it produces per-model coefficient profiles that reveal where a model's execution breaks down, not just how often. Across five models evaluated on 300 tasks each, we find distinct failure profiles that aggregate accuracy alone cannot distinguish. The benchmark is fully synthetic, deterministic, and parameterized for targeted evaluation of individual cognitive components.
