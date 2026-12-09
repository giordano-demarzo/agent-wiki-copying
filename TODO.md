# To do before submission

State on 9 December 2026. `paper/` holds the text as on Overleaf at commit `acfd704` (8 Dec, evening; unchanged on 9 Dec);
Overleaf stays the place where the text is edited. Tick items when done.

## 1. New laboratory runs (GPU server)

- [x] Fig. 4a: add laboratory points between the existing ones (pages of 0, 1, 2, 3, 7, 11, 19 and 32 notes now;
      for example 5 notes), for gpt-oss-20b and GPT-6.1 Sol, 25 agents per country, four countries.
      Scripts: `lab/panel_a_model.py`, `lab/real_support.py`; results in `lab/data/answers/panel_a_<model>.jsonl`.
      Done 8 Dec: 4, 8 and 16 notes for both models (Sol $1.80). Fig. 4a now uses the grid 0, 1, 2, 4, 8, 16, 32 (powers of
      two up to 32, the largest page in the data); the earlier 3, 7, 11, 19 stay in the SI table and in a robustness fit.
- [x] Fig. 4c: chains from 2, 4, 8 and 16 notes for both models (Sol $11.49); the figure draws 2, 4, 8, 32, the SI figure
      of the chains all six starting pages 1 to 32.
- [ ] Extended Data Fig. of checking in six models: design A at 2, 4, 8, 16 notes for Gemma 4 31B, Gemma 4 26B-A4B,
      Qwen3.8 27B, Ministral 3 14B (`lab/run_replications.sh`, DESIGNS=A PILOT=0; running since 9 Dec). Then regenerate
      `lab/si_models_checking.py`, `src/si_lab.py` (tables) and commit `lab/data/answers/replicate_<model>.jsonl`.
- [x] Check first that GPT-6.1 Sol can still be called through the API. If not, decide whether the new points are
      run for gpt-oss-20b only.
- [ ] Optional robustness run with a seventh model released close to the period of the edits, Fig. 2 experiments only
      (`lab/run.py`, `lab/run_copying.sh`), to be added to the Extended Data figure of the six models.
- [ ] After any new run: `python lab/stats_tests.py`, `python lab/stats_mosaic.py --write` and `python lab/si_stats_tables.py`,
      then update the numbers quoted in Results, Methods, SI S6 and S7, and Extended Data Table 1.

## 2. Figures (one regeneration pass, after the runs)

Wording, in every axis label, legend and generated table:
- [x] "handles" becomes "agents" (about 29 files in `src/` mention the word; for example "handles per page, $k$").
- [x] "right" becomes "correct" for answers and notes (`lab/fig4_checking.py`, `lab/ed_checking_models.py`, `src/si_lab.py`,
      `src/answers_record.py`, `src/fig1_episode.py`).
- [x] "task-mates" becomes "same-task agents" (`src/fig2_wild_lab.py`, `src/fig3_rule.py`, `src/ed_figures.py`; nine files in all).
- [x] "record" becomes "data" in legends and generated tables (text, SI and Extended Data now say "data" everywhere; "a record" is kept only for one observation of a regression).
- [x] "padded" becomes "wrong value" in legends and generated tables (the SI now uses "wrong value", defined once in S7).
- [x] Generators of si_table_lab_design, si_table_lab_models, si_table_lab_agreement, si_table_logit, si_table_agreement: "correct" for "right", "data" for "record" (edited by hand in `paper/tables/`).

Design:
- [x] Fig. 1a: change the direction of the read arrow so that it shows the agent reading.
- [x] Fig. 2: colours with more contrast, safe for colour-blind readers, with common names (the caption now says "vermilion" and "amber").
- [x] Fig. 2: bootstrap intervals on the plotted points in all three panels, in place of Wilson intervals in a and c
      (the slopes already have bootstrap intervals, `lab/stats_tests.py`); then change the caption.
- [x] ~~Fig. 3a: inset or annotation showing the power law~~ (dropped, 9 Dec: no annotation of the power law in the figure) with its exponent (fitted 1.45, 95% interval 1.37 to 1.52; theory 3/2).
- [x] Fig. 3b: the legend in one place (now half inside the panel and half below).
- [x] Fig. 4a: fix the x scale, and add the new laboratory points.

Generated tables (the `.tex` files in `paper/tables/` were edited by hand on Overleaf; the generators must give the same text,
or the next run brings the old words back):
- [x] si_table_clogit, si_table_families, si_table_reg_pages, si_table_reg_names, si_table_robustness, si_table_samples,
      si_table_twoway, table_regressions: "agents" for "handles", "same-task agents" for "task-mates".
- [ ] SI table of the two OECD values: header "wrong" and "correct".
- [x] Extended Data Table 1 (slopes with intervals) is typed by hand in `paper/extended_data.tex`; generate it from `lab/stats_tests.py`.

## 3. Text (on Overleaf)

After the figure pass of 8-9 Dec (figures, tables and numbers are in the repository; the text still has the old ones):

Figure 2 and colours (gpt-oss-20b is now blue, GPT-6.1 Sol orange, Okabe-Ito; the other models greens, reddish purple, vermilion):
- [ ] `main.tex`, Fig. 2 caption: "gpt-oss-20b (vermilion) and GPT-6.1 Sol (amber)" -> "(blue) ... (orange)".
- [ ] `main.tex`, Fig. 2 caption: "bars are 95\% confidence intervals (Wilson in a and c)" -> "bars are 95\% bootstrap intervals,
      resampling agents (a, b) or pages (c) in the data and trials in the laboratory (2,000 resamples)".
- [ ] `extended_data.tex`, Fig. ed:models_copying caption: "vermilion", "amber" -> "blue", "orange"; "Gemma ... (blues)" -> "(greens)",
      "Qwen3.8 27B (purple)" -> "(reddish purple)", "Ministral 3 14B (green)" -> "(vermilion)"; intervals bootstrap as in Fig. 2.
- [ ] `extended_data.tex`: replace the typed Extended Data Table 1 by `\input{tables/ed_table_slopes}` (generated by
      `lab/stats_tests.py`, identical numbers).

Figure 4 (grid of powers of two):
- [ ] `main.tex`, Fig. 4 caption: "vermilion", "amber" -> "blue", "orange"; panel c "starts with 1, 3, 7 or 32 notes" -> "2, 4, 8 or 32 notes";
      panel a: the axis is linear from 0 to 1 and logarithmic above.
- [ ] `main.tex`, Results (Collective failure): "fell abruptly for GPT-6.1 Sol, from 90\% with three agreeing notes to 15\% with seven"
      -> "from 96\% with two agreeing notes to 73\% with four and 17\% with eight". "to 41\% with 32" for gpt-oss-20b is unchanged.
- [ ] `main.tex`, Results: "with GPT-6.1 Sol, seven agreeing notes were enough for the wrong answer to persist through all 30 agents
      in 18 of 20 chains" -> "eight agreeing notes ... in 18 of 20 chains" (four notes: 8 of 20; sixteen: 20 of 20).
- [ ] `main.tex`, Methods (laboratory): "pages hold 0, 1, 2, 3, 7, 11, 19 or 32 notes" -> "0, 1, 2, 4, 8, 16 or 32 notes";
      "(800 agents per model)" -> "(700 agents per model)"; coefficients "$-1.03$ ($-1.21$ to $-0.85$)" -> "$-1.12$ ($-1.32$ to $-0.92$)"
      for gpt-oss-20b and "$-4.91$ ($-5.68$ to $-4.15$)" -> "$-4.43$ ($-5.19$ to $-3.67$)" for GPT-6.1 Sol.
- [ ] `main.tex`, Methods (collective chains): "Pages start with 1, 3, 7 or 32 wrong notes" -> "with 1, 2, 4, 8, 16 or 32 wrong notes
      (Fig. 4c draws 2, 4, 8 and 32; all six in Supplementary Information S7)".
- [ ] `si.tex`, S7 (pages of Fig. 4a): "The pages hold 0, 1, 2, 3, 7, 11, 19 or 32 notes" -> "0, 1, 2, 4, 8, 16 or 32 notes (earlier runs
      with 3, 7, 11 and 19 notes are in Table tab:lab_agreement)"; "Of the 567 gpt-oss-20b agents that checked, one answered the wrong
      value, and 8 answered correctly without checking; GPT-6.1 Sol ... 7 times out of 408" -> "Of the 505 ..., one ..., and 7 ...;
      GPT-6.1 Sol ... 8 times out of 390" (on all eleven page sizes: 754, 2, 14; 503, 13).
- [ ] `si.tex`, S7 (regressions): "the coefficient of $\log(1+n)$ is $-1.03$ ($-1.21$ to $-0.85$)" and the Sol value as in Methods;
      add one sentence on the fit over all eleven page sizes: $-1.05$ ($-1.22$ to $-0.88$) and $-4.66$ ($-5.26$ to $-4.07$), 1,100 agents.
- [ ] `si.tex`, S7 (chains): starting pages 1, 2, 4, 8, 16, 32 for both models (the earlier 3, 7, 19 are in Table tab:lab_chains);
      "Without smoothing ..." -> gpt-oss-20b 5, 0, 4, 8, 14, 46\% and GPT-6.1 Sol 0, 5, 40, 90, 100, 100\% for 1, 2, 4, 8, 16, 32;
      "of the 20 chains starting from 7 notes, 18 ..." -> "from 8 notes, 18 ..." (from 4 notes 8 of 20). Numbers in `results/stats_tests.txt`, section 9.
- [ ] `si.tex`, captions of figS_chains, figS_oss_controls (panel a now every page size; panel c keeps the grid of the repeat)
      and ed_checking_models (grid 0 to 32 by powers of two).
- [ ] `extended_data.tex`, Fig. ed:models_checking caption: "Pages of 0, 1, 3, 7, 11, 19 or 32 notes" -> "Pages of 0 to 32 notes
      (powers of two, and 3, 7, 11, 19)", once the open-model runs are in; colours as above.

Terminology of the model (decided 9 Dec, option B of REVIEW_REPLIES T5). $s$ is the **independence**, the probability
that a choice does not copy; $\pi$ is the **baseline preference**, the form taken when the agent chooses on its own.
"prior" is no longer used for either; $\mu_A=s\pi$ and $\mu_B=s(1-\pi)$ appear only in Methods and SI, where they are
fitted. Figures done (`src/fig4_model.py`, `src/si_figures.py`: axes "independence, $s$" and "distance from the baseline
preference, normalized"). Text on Overleaf:
- [ ] `main.tex` l. 79-84, Eq. 1 and the paragraph after it. Write the equation as $P(A\mid\rho)=s\pi+(1-s)\rho$ only
      (drop the $\mu$ form) and replace the definitions by: "Here $\rho$ is the share of option $A$ among what the agent
      looks at. With probability $1-s$ the agent copies, taking the form of something in view, whether on the page, in
      the feed or in its own earlier writing; with probability $s$ it chooses independently, taking $A$ with probability
      $\pi$. We call $s$ the independence of the choice and $\pi$ the baseline preference. Independence is small for words
      invented on the wiki, and large for capitalization and number formats, which are the language models' own way of
      writing (Supplementary Information S4)." (Also fixes "the agent look at".)
- [ ] `main.tex` l. 75, Fig. 3 caption (b): "Distance between the final share of a form and its baseline preference $\pi$,
      in units of the fluctuation of $N$ choices made without copying, $\sqrt{\pi(1-\pi)/N}$, against the independence $s$."
      "five prior directions" -> "five baseline preferences"; "the fit puts one prior at zero, so that the direction $\pi$
      is not identified ... largest value of that prior" -> "the fit puts $\mu_A$ or $\mu_B$ at zero, so that $\pi$ is not
      identified ... largest value of that parameter".
- [ ] `main.tex` l. 75, Fig. 3 caption, the band of (b) is now simulated, as in (a): "band, the 10th to 90th percentile of
      single realizations for a Gaussian final share" -> "the grey bands show the 5th to 95th percentile of the simulations:
      in (a) over 200 runs, in (b) over the single simulated conventions and name features at each $s$ (500 at each point)".
- [ ] `main.tex` l. 90: "$\pi=\mu_A/s$ the share that the agents' prior alone would produce" -> "$\pi$ the baseline preference".
- [ ] `main.tex` l. 95: "distance from the prior, normalized by the fluctuations of $N$ independent choices" -> "distance from the
      baseline preference, normalized by the fluctuations of $N$ choices made without copying".
- [ ] `main.tex` l. 97: "dependence of collective predictability on prior strength" -> "on independence"; "distance from the
      prior" -> "from the baseline preference"; "where the prior is fitted on the same uses" -> "where $s$ and $\pi$ are fitted
      on the same uses"; "When priors are weak, copying amplifies" -> "When agents rarely choose independently, copying
      amplifies"; "when priors are strong" -> "when independence is high".
- [ ] `main.tex` l. 104: "weak priors make collective outcomes difficult to predict" -> "low independence makes collective outcomes
      difficult to predict"; "plays the role of the prior strength $s$" -> "plays the role of the independence $s$".
- [ ] `main.tex` l. 106: "the effective prior strength $s$ depends on the collective state, and a page filled with notes repeating
      a wrong value lowers it" -> "the effective independence $s$ ...". (With R6: independence also falls as more uses are in view.)
- [ ] `main.tex` Methods l. 205-214: keep $\mu_A=s\pi$, $\mu_B=s(1-\pi)$ as the fitted parameters; "collective distance from the
      prior" -> "from the baseline preference"; heading l. 233 "Collective distance from the prior" -> "Collective distance from
      the baseline preference"; l. 271 "at its fitted priors" -> "at its fitted $s$ and $\pi$". Add once in Methods: "In the
      noisy voter model $s$ is the noise or innovation rate \cite{kirman1993}."
- [ ] `si.tex` (about 35 places), mechanical: "prior strength" -> "independence"; "prior probabilities" -> "parameters $\mu_A$
      and $\mu_B$"; "fitted priors" / "fit of the priors" -> "fitted $s$ and $\pi$" / "fit of $s$ and $\pi$"; "puts one prior at
      zero" -> "puts $\mu_A$ or $\mu_B$ at zero"; "both priors above zero" -> "$\mu_A$ and $\mu_B$ both above zero"; "strong
      / weak prior" -> "high / low independence"; "distance from the prior" -> "from the baseline preference"; paragraph
      heading l. 253 "What the prior strength counts" -> "What the independence counts". Keep l. 371 (a quotation) and change
      l. 409 "the same priors or checking rates" -> "the same baseline preferences or checking rates".
- [ ] `extended_data.tex` l. 24 "the strength of their prior for this choice" -> "their independence in this choice"; l. 32
      "fitted priors" -> "fitted $s$ and $\pi$", "the prior probabilities $\mu_A$ and $\mu_B$" -> "the parameters $\mu_A$ and $\mu_B$".

Captions and Methods:
- [ ] Captions of Fig. 2 and Fig. 3: rewrite in full, plain sentences (for example "The grey band shows the 5th to 95th percentile of 200 simulated runs.").
- [ ] Fig. 3 caption: "baseline preference" in place of "prior" (covered by the terminology items above).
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

## Done on 8 and 9 December, figure pass (for reference)

- Okabe-Ito colours for the laboratory models (`src/style.py`); Fig. 1a read arrows from the agent; Fig. 2 cluster-bootstrap
  intervals on every point and two-line axis labels; Fig. 3b one legend; Fig. 4a symmetric-log axis on the grid of powers of two,
  Fig. 4c starting pages 2, 4, 8, 32; SI figure of the chains on 1 to 32; six-model figures on the same axis.
- Wording of every axis, legend and generated table: "agents", "same-task agents", "correct", "data", "wrong value".
- `lab/stats_tests.py` on the new grid, with a robustness fit on every page size, and writing Extended Data Table 1.
- Cache rebuilt from the release with the pipeline of 29 Nov; `run_all` runs clean; outside the laboratory no number changed.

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
