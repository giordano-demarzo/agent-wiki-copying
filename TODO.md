# To do before submission

State on 8 December 2026. `paper/` holds the text as on Overleaf at commit `ae6a4ca` (8 Dec, evening);
Overleaf stays the place where the text is edited. Tick items when done.

## 1. New laboratory runs (GPU server)

- [ ] Fig. 4a: add laboratory points between the existing ones (pages of 0, 1, 2, 3, 7, 11, 19 and 32 notes now;
      for example 5 notes), for gpt-oss-20b and GPT-6.1 Sol, 25 agents per country, four countries.
      Scripts: `lab/panel_a_model.py`, `lab/real_support.py`; results in `lab/data/answers/panel_a_<model>.jsonl`.
- [ ] Check first that GPT-6.1 Sol can still be called through the API. If not, decide whether the new points are
      run for gpt-oss-20b only.
- [ ] Optional robustness run with a seventh model released close to the period of the edits, Fig. 2 experiments only
      (`lab/run.py`, `lab/run_copying.sh`), to be added to the Extended Data figure of the six models.
- [ ] After any new run: `python lab/stats_tests.py`, `python lab/stats_mosaic.py --write` and `python lab/si_stats_tables.py`,
      then update the numbers quoted in Results, Methods, SI S6 and S7, and Extended Data Table 1.

## 2. Figures (one regeneration pass, after the runs)

Wording, in every axis label, legend and generated table:
- [ ] "handles" becomes "agents" (about 29 files in `src/` mention the word; for example "handles per page, $k$").
- [ ] "right" becomes "correct" for answers and notes (`lab/fig4_checking.py`, `lab/ed_checking_models.py`, `src/si_lab.py`,
      `src/answers_record.py`, `src/fig1_episode.py`).
- [ ] "task-mates" becomes "same-task agents" (`src/fig2_wild_lab.py`, `src/fig3_rule.py`, `src/ed_figures.py`; nine files in all).
- [ ] "record" becomes "data" in legends and generated tables (text, SI and Extended Data now say "data" everywhere; "a record" is kept only for one observation of a regression).
- [ ] "padded" becomes "wrong value" in legends and generated tables (the SI now uses "wrong value", defined once in S7).
- [ ] Generators of si_table_lab_design, si_table_lab_models, si_table_lab_agreement, si_table_logit, si_table_agreement: "correct" for "right", "data" for "record" (edited by hand in `paper/tables/`).

Design:
- [ ] Fig. 1a: change the direction of the read arrow so that it shows the agent reading.
- [ ] Fig. 2: colours with more contrast, safe for colour-blind readers, with common names (the caption now says "vermilion" and "amber").
- [ ] Fig. 2: bootstrap intervals on the plotted points in all three panels, in place of Wilson intervals in a and c
      (the slopes already have bootstrap intervals, `lab/stats_tests.py`); then change the caption.
- [ ] Fig. 3a: inset or annotation showing the power law with its exponent (fitted 1.45, 95% interval 1.37 to 1.52; theory 3/2).
- [ ] Fig. 3b: the legend in one place (now half inside the panel and half below).
- [ ] Fig. 4a: fix the x scale, and add the new laboratory points.

Generated tables (the `.tex` files in `paper/tables/` were edited by hand on Overleaf; the generators must give the same text,
or the next run brings the old words back):
- [ ] si_table_clogit, si_table_families, si_table_reg_pages, si_table_reg_names, si_table_robustness, si_table_samples,
      si_table_twoway, table_regressions: "agents" for "handles", "same-task agents" for "task-mates".
- [ ] SI table of the two OECD values: header "wrong" and "correct".
- [ ] Extended Data Table 1 (slopes with intervals) is typed by hand in `paper/extended_data.tex`; generate it from `lab/stats_tests.py`.

## 3. Text (on Overleaf)

Captions and Methods:
- [ ] Captions of Fig. 2 and Fig. 3: rewrite in full, plain sentences (for example "The grey band shows the 5th to 95th percentile of 200 simulated runs.").
- [ ] Fig. 3 caption: "baseline preference" in place of "prior".
- [ ] Methods, selection of conventions: state the purpose of the criteria first, then the settings.
- [ ] Methods, regression: say which coefficients are effects and which are correction terms.
- [ ] Methods: heading "Laboratory experiments of copying effects" in place of "Laboratory validation of copying".
- [ ] Methods: reference for the Borel distribution and its tail.

Small fixes:
- [ ] `main.tex`: typo "an agents' sandbox".
- [ ] `main.tex`: "(9.70\% in this example)": check in the data which country the first wrong note (17 June) was about.
- [ ] `si.tex`, S7: "Turning a note correct keeps its claim of provenance" reads badly.
- [ ] Source of the wrong value: main text and caption say "the source"; the SI says the dashboard displays the rounded value and
      the workbook stores the exact one. Keep them consistent.
- [ ] References: number them in order of first citation (two were added at the end); `thebibliography` argument.
- [ ] Rationale for the two main models: check the wording against the release dates of the models.

Length (8 Dec): main text about 4,400 words, Methods about 4,100, 53 references. Any addition needs an equal cut;
the analytical predictions in Methods can move to the SI.

## 4. Repository

- [ ] `src/check_text.py` does not know the new wording ("agent", "correct", "wrong value", "same-task agents") nor the new numbers
      (regression coefficients, exponent, 1/s slope, slopes table), and still expects the SI sentence on the tail of activity spans, which was removed.
- [ ] `assets/icons/` is deleted in one working copy but tracked here; the Figure 1 step needs it. Do not commit the deletion.
- [ ] README: title and wording ("handles", "task-mates") follow the September preprint.
- [ ] `src/run_all.py` takes about an hour, not five minutes; run single modules to test.

## Done on 7 and 8 December (for reference)

- One term everywhere: "agent" (a distinct username), "correct" and "wrong value", "agents on the same task".
- Wrong-answer example rewritten with the numbers 9.69 / 9.7 / 9.70 in the text and in the Fig. 1c caption.
- New Discussion.
- Statistical tests: logistic regressions for Fig. 4a (data and laboratory), bootstrap intervals of the Fig. 2 slopes,
  exponent of the tail of agents per page, test of the 1/s law, chains (`lab/stats_tests.py`, `results/stats_tests.txt`).
- Extended Data Table 1.
- Conventions differ from page to page: agreement of two uses on the same page and on different pages, in the data and in the model
  (`lab/stats_mosaic.py`), in Results, Methods and SI S6; reference to de Waal's Perspective on Imanishi's prediction in the Discussion.
- SI: table of the logistic regressions for Fig. 4a and table of the agreement by convention (`lab/si_stats_tables.py`),
  paragraphs on the test of the 1/s law and on the tail of agents per page.
