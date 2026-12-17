# results/rewriter/

Everything behind the rewriter numbers in the top-level README. `python src/main.py rewriter-eval` rebuilds
`summary.json` from these files and `results/stress_test/deberta/pred.jsonl`.

| Path | Contents |
|---|---|
| `test_v1/<method>.jsonl` | 300 rewrites per method, `{"id", "method", "orig", "text"}`; methods `prompt`, `prompt_sampled`, `best_of_n`, `sft`, `sft_dpo` |
| `test_v1/<method>_generation_config.json` | exact model revision, adapter hashes, prompt and decoding settings |
| `test_v1/test_v1_index.jsonl` | the 600 test passages (300 AI, 300 human) with label, subset, domain, generator |
| `meaning_review/<method>.jsonl` | blind meaning verdict for every rewrite, `{"id", "verdict", "problem"}` |
| `meaning_review/best_of_n_recheck.jsonl` | second blind review of 50 best-of-N picks (45 "same") |
| `summary.json` | still flagged, evades, meaning kept, evade + keep, McNemar tests |
| `bertscore.json` | BERTScore of each rewrite against its source (roberta-large, rescaled) |
| `training/sft_v3/`, `training/dpo_v2/` | training config and per-step log of the released adapters |
| `dev/` | the 200 dev passages rewritten by every development version, with detector scores |

`test_v1/` is the same set the stress test reads from `data/stress_test/detector_eval_test_v1/`. It is evaluation
only: nothing was trained, tuned or selected on it.

## Meaning review

Each rewrite was shown next to its source, without the method name, in shuffled batches of 20, and judged by an
stronger LLM acting as reviewer, with this rubric:

> Does the target MEAN THE SAME as the source?
>
> Mark "different" only if the target does at least one of these:
> - says something the source does not say: an invented fact, claim, detail, cause or opinion;
> - contradicts the source or reverses its meaning;
> - changes a specific detail: who did what, gender, a number or amount, a date, a place, a name, or degree and
>   certainty (e.g. "some" -> "most", "may" -> "will");
> - leaves out a substantive point the source makes. Dropping filler, greetings, repetition or redundant wording
>   is fine.
>
> These are NOT problems; mark "same":
> - different wording, sentence order, merged or split sentences, a different register;
> - the same quantity written differently ("one apple and one more apple" = "two apples");
> - equivalent names ("in the Netherlands" = "Dutch");
> - keeping the source's own contradictions or oddities, or smoothing garbled text without adding information;
> - a much shorter target when the source was mostly repetition or filler;
> - a target identical to the source.
>
> For every "different" verdict, "problem" must quote the specific changed, invented or missing words.

The same rubric was used to check the SFT pairs and to build the DPO pairs. An automatic NLI check was tried first
and dropped: on review, 90 of its 93 "contradiction" flags were false alarms.

Best-of-N walks each passage's 8 candidates from lowest to highest P(AI) and keeps the first one judged "same"
(737 candidates reviewed; a verbatim copy counts as "same"; 17 passages with no such candidate are returned
unchanged). All its picks therefore keep the meaning by construction, and `best_of_n_recheck.jsonl` checks 50 of
them again.
