# Correct on the Sample, Wrong on the Data

Replication package for the article *Correct on the Sample, Wrong on the Data: Silent Errors in Batch Data Scripts Written by Coding Agents* (Xichu Tan, submitted to The Journal of Systems and Software).

Coding agents write data scripts on a small sample; the script then runs on complete data that the agent never saw. The article measures how often such a script is right on the sample and silently wrong on the complete data, and evaluates a detector that runs the unchanged script on both data sets and reports row events seen only on the complete data (a *coverage gap*).

## Contents

| Path | What it is |
|---|---|
| `code/` | Benchmark generators and reference programs, agent harnesses, the tracer and detector, the baselines and the second-implementation comparisons. Each file starts with a one-line description; parameters are set at the top of each file. |
| `paper/` | LaTeX source of the article and the supplement, and `paper_numbers.py`, which computes every number, table and figure from the result files. |
| `stations_pick.csv` | The 64 NOAA ISD stations used by the weather domain. |
| Release asset `tasks.tar.gz` | The 218 tasks (plus the 60 tasks with an omitted rule): description, sample given to the agent, complete data, and the two reference answers. |
| Release asset `runs.tar.gz` | Every agent run (delivered script, agent transcript, outcome), detector and baseline results, the code reviews and the second-implementation comparisons. |

Extract both assets at the repository root; they create `data/`. All paths in the code are relative to the repository root.

## Reproducing the numbers of the article

```bash
tar xzf tasks.tar.gz && tar xzf runs.tar.gz
pip install pandas==3.1.2 numpy==2.5.5 duckdb==2.0.1 polars==2.2.0 matplotlib
bash paper/build.sh        # recomputes numbers.tex, the tables and figures, and compiles main.pdf
```

`paper_numbers.py` reads only the files under `data/`; no model is called.

## Re-running the experiments

1. **Tasks** (`code/gen_tasks.py`, `code/gen_undoc.py`). Retail data are generated with the TPC-H extension of DuckDB (scale factor 0.05, then modified). Flights use the `nycflights13` package, version 0.0.3 (public domain). Weather uses the 2023 files of the Integrated Surface Database (NOAA, global-hourly) for the stations in `stations_pick.csv`. Seeds are fixed in the files.
2. **Agents.** Open-weight models: `code/run_agent.py` with mini-swe-agent 2.4.6 and vLLM 0.34.0 (models and sampling settings in Table 9 of the article). Claude Sonnet 5.5: `code/run_frontier.py` in Claude Code with a single sandbox tool (`code/mcp_sandbox.py`). Scripts run without network access.
3. **Detection** (`code/e2_detect.py`, tracer in `code/e2_trace.py`). The detector needs the script, the sample, the complete data and the time zone named in the description. Baselines are in the same file; the model review is `code/e5_review.py`.
4. **Second implementations** (`code/twin_second.py`, `code/twin_ref_undoc.py`, profile in `code/twin_facts.py`).

## Notes

- The retail data are derived from TPC-H generator output; they are not TPC benchmark results.
- Agent transcripts are kept as recorded, except that the start-up line of the Claude Code stream (local plug-in configuration) and rate-limit notices were removed.
- Code comments were removed when the package was built; the logic is unchanged.

## Licence

Code: MIT (see `LICENSE`). Generated tasks, agent runs and results: CC BY 4.0. Source data keep their own terms: nycflights13 (CC0), NOAA ISD (U.S. Government work), TPC-H generator output (TPC end-user licence).
