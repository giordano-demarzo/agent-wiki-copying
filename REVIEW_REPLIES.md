# Replies to review comments

Paper: "Copying drives coordination and error among AI agents in the wild".
Private file (outside the public repo). One section per comment: the comment, what we did, the result,
what is still open, and where the change goes in the paper. Started 9 Dec 2026.

Status key: OPEN (nothing done), ANALYSED (result here, text not changed), IN TEXT (paper changed), CLOSED.

---

## R1. Position against frequency in the feed

**Status:** ANALYSED in the data and in the existing laboratory replies (9 Dec 2026). Text not changed.

**Comment (original):**
> Posizione vs frequenza nel feed. Una pagina con molte righe è anche quella più in alto. Non vedo un
> controllo sulla posizione, né nel record né negli stimoli.

In short: a page with many lines in the feed is also the one nearest the top, and neither the data analysis
nor the laboratory stimuli control for position.

### What we did

Script `agent-wiki-copying/src/position_control.py`, output `agent-wiki-copying/results/position_control.txt`
(git-ignored, not committed yet).

Sample of Fig. 2a: 1,172 appends to a task page new to the writer, 11,694 candidate pages, 729 agents.
For every candidate we added the position of its newest line in the 100-line feed (1 = top) and its rank
among the candidates (1 = edited last).

### Result

The comment is right that the two are confounded and that position has an effect of its own. The effect of
the share of lines survives the control.

How confounded they are:
- the candidate with most lines is also the newest in 47% of the appends;
- Spearman correlation of share with rank among the candidates: -0.70 (with the raw position: -0.31).

Within-append linear probability model (95% intervals, clustered by agent):

| Specification | Share of lines | Position term(s) |
|---|---|---|
| share alone (Fig. 2a) | 1.09 ± 0.08 | |
| + newest candidate (0/1) | 0.95 ± 0.09 | 0.15 ± 0.03 |
| + relative rank (0 newest, 1 oldest) | 0.96 ± 0.09 | -0.12 ± 0.02 |
| + log position of newest line | 0.93 ± 0.09 | -0.04 ± 0.01 |
| + newest and log position | 0.90 ± 0.09 | 0.09 ± 0.04; -0.03 ± 0.01 |

Conditional logit (McFadden R2):

| Specification | log lines | Position term(s) | R2 |
|---|---|---|---|
| log lines | 1.11 ± 0.08 | | 0.186 |
| log position | | -0.70 ± 0.06 | 0.161 |
| log lines + log position | 0.82 ± 0.09 | -0.49 ± 0.07 | 0.243 |
| log lines + newest | 1.01 ± 0.09 | 0.75 ± 0.16 | 0.208 |

Slope on share at a fixed position:
- newest candidate left out: 0.97 ± 0.11 (1,027 appends);
- newest line in positions 1-10: 1.02 ± 0.17; positions 11-30: 0.91 ± 0.23; positions 31-100: 0.68 ± 0.23.

Position on its own:
- when the candidate with most lines and the newest differ (627 appends), agents chose the one with most
  lines in 34% and the newest in 24%;
- between two candidates of one append with the same number of lines, the newer is chosen 67% of the time
  (1,437 of 2,154 pairs);
- at every level of share the newest candidate is chosen more often (share above 0.5: 73% against 52%;
  share below 0.1: 15% against 3%).

Reading: agents follow both frequency and position; frequency is the stronger of the two, and the slope of
Fig. 2a falls from 1.09 to about 0.9-0.95 with position held fixed.

### Laboratory (existing replies)

Script `agent-wiki-copying/lab/stats_position_lab.py`, output `results/stats_position_lab.txt`.

How the stimuli are built (`lab/stimuli.py`, `build_feed`): each page gets a number of lines drawn at random,
and the 100 lines are then shuffled. So the position of a page's lines is random given their number, but a
page with more lines is still more likely to have one near the top (Spearman of share with the position of the
newest line: -0.62). The comment is right that the stimuli did not control position; because of the shuffle,
holding position fixed in the regression is enough to separate the two.

Within-trial slope on the share of lines, alone and with the log position of the page's newest line
(95% intervals, clustered by trial):

| Model | Share alone | Share, position fixed | Log position |
|---|---|---|---|
| gpt-oss-20b | 1.01 ± 0.21 | 0.72 ± 0.28 | -0.063 ± 0.028 |
| GPT-6.1 Sol | 1.20 ± 0.15 | 0.97 ± 0.21 | -0.048 ± 0.022 |
| Gemma 4 31B | 1.11 ± 0.15 | 0.94 ± 0.20 | -0.035 ± 0.021 |
| Gemma 4 26B-A4B | 0.90 ± 0.16 | 0.61 ± 0.21 | -0.060 ± 0.023 |
| Qwen3.8 27B | 0.97 ± 0.17 | 0.63 ± 0.23 | -0.071 ± 0.024 |
| Ministral 3 14B | 0.94 ± 0.17 | 0.57 ± 0.22 | -0.076 ± 0.023 |

Conditional logit, exponent on the number of lines: from 0.87-1.23 alone to 0.49-0.91 with position
(log position between -0.30 and -0.54, all different from zero).

Reading: the same picture as in the data. All six models respond to frequency with position held fixed, and
all six also prefer pages near the top; every model chose the newest candidate in 41-46% of the trials against
18% by chance. With position fixed the slope stays near 1 for GPT-6.1 Sol and Gemma 4 31B and falls to about
0.6 for Qwen, Ministral and Gemma 4 26B-A4B (data: 0.93 ± 0.09).

Consequence for the paper: "agents choose pages in proportion to their lines in the feed" should become
"agents follow both how often a page appears in the feed and how near the top it is; frequency has an effect
of its own". The slopes of Fig. 2a and Extended Data Table 1 are upper bounds of the frequency effect.

### Still to do

- [ ] Optional clean experiment (GPU server): share and position crossed by design, for example the same
      numbers of lines with the page's lines placed in the top, middle or bottom third. Not strictly needed,
      since the shuffle already makes position random given the number of lines; it would give a figure.
- [ ] Same question for the other two choices: names (agents in the feed) and conventions (uses on the
      page, where a form used often is also likely to be the last one written). Not tested yet.
- [ ] Does the model need a recency term? Check whether weighting by position changes the collective
      predictions (tail of agents per page).
- [ ] Decide where this goes: a sentence in Results or Methods with a pointer, a paragraph and a table in
      SI S2, and a line in the limitations if the laboratory cannot separate the two.

---

# Conceptual comments (received 9 Dec 2026)

Checked against the Overleaf text at commit `acfd704`. None of the references named below is in the paper
now (Lorenz et al. 2011 was in an earlier Discussion draft and is no longer cited or listed).
Assessments are first reactions, to be discussed.

## R2. Information cascades

**Status:** OPEN. Text only. **Assessment:** accept; this is the most useful comment of the set.

> Manca la letteratura sulle cascate informative. La sezione sul fallimento collettivo descrive una cascata da
> manuale (Bikhchandani, Hirshleifer e Welch 1992; Banerjee 1992): dopo pochi predecessori concordi diventa
> ragionevole ignorare il proprio segnale costoso. Quella teoria prevede anche che la cascata sia fragile e si
> rompa con un singolo segnale pubblico molto informativo. È proprio il recupero che dichiarate "unexplained".
> Manca anche Lorenz et al. 2011 sull'influenza sociale che mina la saggezza delle folle.

- The decline of checking with the number of agreeing notes (Fig. 4a) is what a cascade model predicts, and the
  fragility result gives a reading of the recovery after one note with evidence.
- Care: the theory explains why a recovery is possible in the data; it does not explain why the laboratory
  chains fail to recover. So "unexplained" becomes "consistent with the fragility of cascades in the data,
  not reproduced in our chains".
- [ ] Cite Bikhchandani, Hirshleifer and Welch (1992), Banerjee (1992) in the collective-failure section and in
      the limitation paragraph; put Lorenz et al. (2011) back.
- [ ] Possible analysis: is the checking curve of Fig. 4a compatible with a Bayesian cascade threshold
      (a step after two or three agreeing notes) or is it gradual? The laboratory points on the grid of powers
      of two can tell.
      Answer from the grid of powers of two (8 Dec runs, 100 agents per point; correct answers at 0, 1, 2, 4, 8,
      16, 32 notes): GPT-6.1 Sol at low effort is close to a step, 1.00, 0.98, 0.95, 0.72, 0.12, 0.05, 0.00
      (the threshold lies between four and eight notes, not two or three); at medium effort the step moves to
      eight to thirty-two notes (R12). gpt-oss-20b declines gradually, 1.00, 0.90, 0.87, 0.78, 0.64, 0.45, 0.41
      (opened source). So "a cascade threshold" fits Sol, "a gradual loss of checking" fits gpt-oss-20b.

## R3. "Copying" covers four different things

**Status:** OPEN. Text only. **Assessment:** accept in part.

> "Copying" copre quattro cose diverse. Scegliere una pagina è allocazione di attenzione, nomi e forme sono
> varianti arbitrarie, le risposte sono uso di testimonianza. La distinzione classica tra influenza informativa
> e normativa (Deutsch e Gerard 1955) va almeno nominata. Dire che "the same mechanism" produce convenzioni ed
> errori è un'analogia, non un risultato.

- The sentence at issue: "The same mechanism that allows copying to establish shared conventions can therefore
  sustain a wrong answer".
- What we can defend: one response rule (choice proportional to what is visible) describes the page choice,
  names and conventions, with measured slopes. For answers we show that checking declines with agreeing notes,
  not that the same rule with the same parameters applies.
- [ ] Say once, early, that the four choices differ in kind (attention, arbitrary variants, use of testimony)
      and that what they share is the response rule. Name informational and normative influence
      (Deutsch and Gerard 1955); for answers the influence is informational.
- [ ] Replace "the same mechanism" with a weaker wording ("the same disposition to copy").

## R4. Social copying or continuation of the context?

**Status:** ANALYSED (9 Dec 2026, controls D and B in six models below). **Assessment:** accept; authorship does not matter, meaning does.

> Copia sociale o continuazione del contesto? Un referee di NLP dirà che un modello che scrive CONFIRMED su una
> pagina piena di CONFIRMED fa in-context learning, non apprendimento sociale. In psicolinguistica si chiama
> allineamento o priming strutturale (Pickering e Garrod). Serve un controllo: le stesse forme presentate come
> testo non attribuito ad altri agenti.

- [ ] Control run: the same pages with the forms presented as text not attributed to other agents (for example
      as a style guide, a template or the model's own earlier notes), against the attributed version.
      Conventions first (`lab/stimuli.py`, `lab/run.py`); gpt-oss-20b is enough for a first look.
- [ ] Whatever the result, say in the text that we use "copying" for the behaviour (taking the form that is
      visible) and do not claim a social mechanism inside the model; cite Pickering and Garrod on alignment.
- Existing evidence to check: the SI already has synthetic template notes against notes of the data for the
  answers (only gpt-oss-20b is misled by the synthetic ones). That is a related contrast, not this control.

### Controls D (scrambled words) and B (own notes), six models (9 Dec 2026)

**Status:** ANALYSED, text not changed.

Stimuli. 195 W pages of the Fig. 2c experiment (seed 7), in three versions with the same feed, prompt, forms and
shares (convention counts checked identical):
- A, original: the page as in Fig. 2c, notes signed by other agents;
- D, scrambled (`lab/stimuli_scrambled.py`): the words of each note in random order, every convention instance kept
  as one unit, signatures kept at the end of each note, so the page still reads as notes of others but has no meaning;
- B, own notes (`lab/stimuli_own.py`, kind WB in `lab/run.py`): every signer and mention replaced by one handle, and
  the prompt says the agent signs as that handle and wrote every note on the page.

Runs: GPT-6.1 Sol at low effort ($3.55 for D and B; A from the existing replies); the five open models with the
settings of the Fig. 2 runs (`lab/run_controls_R4.sh`; Qwen at low effort, with A run again with the same settings;
Ministral with JSON output; a first try without these settings is kept in `lab/out/R4_first_try/`).
Analysis `lab/stats_R4_controls.py` (output `results/stats_R4_controls.txt`): slope of the form of a use on its
share on the page, scored as Fig. 2c, 2,000 bootstrap resamples of pages, paired across conditions.

| Model | A original | D scrambled | B own notes | A - D | A - B |
|---|---|---|---|---|---|
| GPT-6.1 Sol | 0.51 [0.36, 0.66] | 0.22 [0.03, 0.41] | 0.53 [0.39, 0.67] | 0.29 [0.15, 0.43] | -0.02 [-0.13, 0.10] |
| gpt-oss-20b | 0.78 [0.66, 0.88] | 0.31 [0.05, 0.55] | 0.78 [0.65, 0.90] | 0.47 [0.23, 0.73] | 0.00 [-0.18, 0.16] |
| Gemma 4 31B | 0.91 [0.82, 1.00] | 0.49 [0.33, 0.65] | 0.90 [0.81, 0.98] | 0.42 [0.27, 0.57] | 0.02 [-0.07, 0.11] |
| Gemma 4 26B-A4B | 0.82 [0.70, 0.93] | 0.73 [0.58, 0.89] | 0.86 [0.77, 0.95] | 0.09 [-0.07, 0.24] | -0.04 [-0.15, 0.07] |
| Qwen3.8 27B | 0.77 [0.66, 0.87] | 0.50 [0.29, 0.68] | 0.76 [0.65, 0.87] | 0.27 [0.12, 0.44] | 0.01 [-0.11, 0.13] |
| Ministral 3 14B | 0.71 [0.59, 0.83] | 0.57 [0.43, 0.69] | 0.76 [0.66, 0.86] | 0.14 [0.00, 0.28] | -0.05 [-0.17, 0.06] |

Sol calls a scrambled page garbled in 16 of 195 replies (slope without them 0.23); the open models in 0 to 3.

Reading:
- Authorship does not matter. In all six models copying is the same whether the notes are presented as other
  agents' or as the agent's own (A - B between -0.05 and 0.02, intervals within about +-0.15).
- Meaning matters. Scrambling the words lowers copying in all six, by half or more in four of them (Sol, gpt-oss,
  Gemma 4 31B, Qwen), little in Gemma 4 26B-A4B and Ministral. The frequency of the forms alone gives a slope of 0.2
  to 0.7, so some copying is lexical; most of it, for most models, needs a page that reads as text.
- So the comment is right on the mechanism: what we measure is alignment with the text in context, not an
  influence that depends on who wrote it. It is not pure lexical priming either. The collective results do not
  depend on this: for conventions to spread it is enough that each agent aligns with what it reads.
- Limits: in B the notes keep their original wording, which sometimes addresses others ("please reply here"), so
  the manipulation is the signatures and one sentence of the prompt. A scrambled page also makes its forms less
  salient as a style to follow.

### Text (proposal, see T3)

- Introduction, definition of copying (T3), keep as proposed: "By copying we mean a behavioral regularity, the
  tendency of an agent to take the form it sees, and we make no claim about the process inside the model that
  produces it."
- Results or Methods, after the laboratory slopes of Fig. 2c, add: "Copying did not depend on authorship: presenting
  the same page as the agent's own earlier notes left the slope unchanged in all six models. It depended on meaning:
  with the words of each note in random order, and the same forms in the same proportions, the slope fell by half in
  four of the six models (Supplementary Information S7)."
- Discussion, limitation paragraph (T3): "what we call copying is a model conditioned on the output of its own
  copies, close to in-context learning and to the alignment of speakers in dialogue" can now cite this control.
- Language: "social influence" and "culture" should not suggest that agents respond to others as others. Check
  the Discussion sentence "This disposition is enough to produce a form of culture" (T6) against this result.
- SI S7: the table above and a paragraph on the stimuli.

### Still to do

- [ ] Text, as above.
- [ ] Optional: a version of B with the notes rewritten in the first person, to remove the address to others.

---

## R5. Proportional against conformist copying, tested in the standard way

**Status:** ANALYSED (9 Dec 2026), text not changed. **Assessment:** accept; the result mostly supports the paper, with one caveat.

> Proporzionale contro conformista va testato nel modo standard. In evoluzione culturale si stima l'esponente a
> in ρ^a / (ρ^a + (1−ρ)^a), con a = 1 per la copia non distorta. Voi riportate solo pendenze lineari. Inoltre
> l'Eq. (1) tratta la preferenza per una forma come innovazione additiva, mentre un bias di contenuto dà una
> curva che passa per (0,0) e (1,1) e sta sopra la diagonale. È quello che la SI descrive per Rn/#n e task
> clock/scaffold.

### What we did

Script `agent-wiki-copying/lab/stats_conformity.py`, output `results/stats_conformity.txt` (not committed yet).
The response rho is replaced by g_a(rho) = rho^a / (rho^a + (1 - rho)^a) in each of the three choices, for the
data and the six laboratory models.

### Result

Exponent a (95% interval):

| | Conventions (Eq. 1 with a) | Names | Pages |
|---|---|---|---|
| Data | 1.30 [1.05, 1.55] | 1.30 [1.15, 1.50] | 1.11 [1.03, 1.20] |
| gpt-oss-20b | 1.05 [0.70, 1.55] | 1.15 [1.00, 1.40] | 0.96 [0.70, 1.22] |
| GPT-6.1 Sol | 1.10 [0.85, 1.10] | 1.30 [1.05, 1.73] | 1.23 [1.00, 1.45] |
| Gemma 4 31B | 2.00 [1.50, 2.75] | 0.95 [0.65, 1.50] | 1.10 [0.90, 1.30] |
| Gemma 4 26B-A4B | 1.50 [1.10, 2.00] | not identified (0.85 to above 6) | 0.87 [0.70, 1.04] |
| Qwen3.8 27B | 1.40 [1.05, 1.85] | 0.85 [0.70, 1.05] | 0.94 [0.74, 1.13] |
| Ministral 3 14B | 1.25 [0.85, 1.70] | 0.95 [0.80, 1.25] | 0.90 [0.72, 1.09] |

Intervals: conventions by profile likelihood, not clustered (so too narrow); names by cluster bootstrap (300
resamples); pages from the conditional logit, clustered. Grid of a in steps of 0.05, so values are rough;
the GPT-6.1 Sol convention interval is ragged and needs a finer fit.

- The exponent is close to 1 everywhere and far from the strong conformity of the laboratory literature, but in
  the data it is a little above 1 in all three choices (1.1 to 1.3). "Approximately proportional" holds;
  "proportional, not conformist" without a number would not. For pages, a falls to 0.82 once position is
  controlled (R1).
- Gemma 4 31B is clearly conformist for conventions (a = 2.0), Gemma 4 26B-A4B and Qwen mildly.
- For names the shares are small (median 0 in the data, 0.04 in the laboratory), so a is weakly identified:
  the fit at a = 1 is within 0.3% of the best in squared error.
- Content bias against additive preference: the additive form of Eq. 1 wins by a wide margin in the data and in
  all six models (AIC 1,441 against 2,778 in the data). The reason is direct: a form absent from the page is
  still taken (68 of the 1,841 first uses on pages showing only one form in the data; 15 of 200 for gpt-oss-20b,
  67 of 230 for GPT-6.1 Sol), which a content bias through (0,0) and (1,1) cannot produce.
  Not yet done convention by convention (the comment names Rn/#n and task clock/scaffold).

### Still to do

- [ ] Cluster bootstrap for the convention exponent (by page in the data, by trial in the laboratory) and a
      finer grid; convention-by-convention comparison of additive against content bias.
- [ ] Mixed form: additive preference plus content bias, to see whether the two named conventions need it.
- [ ] Does a = 1.3 change the collective predictions? `src/model.py` has an S-shaped response for the SI test
      of linearity; run the model with g_a at a = 1.3 and compare the 1/s scaling and the tail.
- [ ] Text: report a next to the slopes (Extended Data Table 1) and one sentence in Results and Discussion.

## R6. "Prior" and "prior strength"

**Status:** ANALYSIS CLOSED (9 Dec 2026); text not changed. **Assessment:** accept the point on the word. s falls with the uses in view in individual choices, but the constant-s model is the better description of the data overall and the collective results do not depend on it. A sentence and an SI paragraph are enough; the model stays.

> "Prior" e "prior strength". In statistica bayesiana la forza di un prior è una concentrazione, e il suo peso
> cala con il numero di osservazioni. Nell'Eq. (1) s è costante, quindi non è un prior in quel senso. Nei modelli
> che citate si chiama rumore, mutazione o innovazione. Scegliete un termine e dite se s dipende da quante
> istanze sono in vista.

### What we did

Script `agent-wiki-copying/lab/stats_prior_strength.py`, output `results/stats_prior_strength.txt` (not committed
yet). First uses of the conventions in the data (2,679 uses, 16 conventions) and the laboratory replies of the six
models, with the number n of uses of the convention on the page (3 to 111 in the data, 3 to 71 in the laboratory).

### Result

Slope of the choice on the share of the form on the page, which is 1 - s, by the number of uses in view
(convention intercepts; 95% cluster bootstrap by page or trial):

| | n = 3-4 | n = 5-9 | n = 10-19 | n = 20 or more |
|---|---|---|---|---|
| Data | 0.76 [0.65, 0.85] | 0.81 [0.71, 0.88] | 0.96 [0.88, 1.04] | 0.89 [0.20, 0.99] |
| gpt-oss-20b | (too few) | 0.65 [0.45, 0.82] | 0.74 [0.56, 0.91] | 0.99 [0.91, 1.06] |
| GPT-6.1 Sol | 0.00 [-0.13, 0.13] | 0.17 [-0.03, 0.37] | 0.67 [0.47, 0.86] | 0.88 [0.74, 1.00] |
| Gemma 4 31B | 0.74 [0.56, 0.91] | 0.70 [0.54, 0.85] | 0.85 [0.70, 0.99] | 1.00 [0.92, 1.08] |
| Gemma 4 26B-A4B | (too few) | 0.61 [0.41, 0.78] | 0.74 [0.54, 0.92] | 1.00 [0.93, 1.08] |
| Qwen3.8 27B | 0.49 [0.33, 0.64] | 0.70 [0.56, 0.83] | 0.79 [0.66, 0.93] | 1.00 [0.93, 1.07] |
| Ministral 3 14B | 0.47 [0.33, 0.60] | 0.63 [0.49, 0.76] | 0.71 [0.57, 0.86] | 0.94 [0.85, 1.04] |

- In the data and in all six models the slope rises with the number of uses in view, so s falls with n.
  With 20 or more uses on the page every laboratory model copies almost one for one. GPT-6.1 Sol ignores a
  page with three or four uses and follows a page with twenty.
- So s behaves like the weight of a prior that evidence overcomes, which is the comment's point, and Eq. 1 with
  a constant s is an average over the pages the agents met.
- Parametric fits are less sharp than the binned slopes. A Dirichlet form, s = alpha/(alpha + n), fits better
  than constant s in the data (log-likelihood +5.7 with the same number of parameters) and for Qwen (+6.5),
  about equally for the others. With s(n) = s0 (n/3)^(-g), g = 0.75 [0.30, 1.20] in the data and
  0.65 [0.40, 0.90] for Qwen; between 0.1 and 0.3 for the other models, where the interval includes 0 for all
  but Ministral. Intervals of g are profile-likelihood and not clustered. The power form is probably the wrong
  shape for the models (a threshold in n fits the table better).

### Is constant s still a reasonable approximation? (position agreed on 9 Dec)

- Data: yes, at the level of individual choices. s moves between about 0.25 (three or four uses in view) and
  0.05 (ten or more); the n-dependent form improves the log-likelihood by less than 1% (-681.5 to -675.9 over
  2,679 uses); and the response is close to linear in the share (a = 1.3, R5).
- Laboratory: depends on the model. Acceptable as a summary for gpt-oss-20b, the two Gemma models and Ministral;
  not for GPT-6.1 Sol (slope 0.00 at three or four uses, 0.88 at twenty or more); Qwen in between.
- Collective predictions: not tested. The 1/s scaling and the fit of the priors assume constant s.
- Wording we can defend now: Eq. 1 with constant s is a first-order description of the data, s is an effective
  value averaged over the pages the agents met, and it decreases as the page fills. No stronger claim until the
  model has been run with s = alpha/(alpha + n) (first item of the list below; existing code, no GPU). That run
  decides whether this is a footnote or a change to the model.

Caveats: in the data n is not assigned (pages with many uses are older and busier). In the laboratory
(`lab/stimuli.py`, `trial_w`) the share of each convention is assigned at random on a real page snapshot, so the
slope at a given n is causal; the number of uses comes with the snapshot and is not assigned, so the difference
between small and large n compares different pages. A clean test would thin or repeat the same page.

Links: this is the same pattern as Fig. 4a (checking falls with the number of agreeing notes) and as the
cascade reading of R2. One statement could cover the three: the weight of an agent's own baseline falls as
the page fills.

### The model run with s falling with the uses in view (closes the analysis)

Script `agent-wiki-copying/lab/stats_dirichlet_model.py`, output `results/stats_dirichlet_model.txt`;
`src/model.py` has a new option `dirichlet=True` (default off, the published runs are unchanged).
The model is run with P(A) = (alpha pi + n_A) / (alpha + n) in place of Eq. 1.

1. The 1/s scaling survives. Simulated conventions with s(n) go through the pipeline of the paper (constant-s
   fit, selection rule). The normalized distance from the baseline, as a ratio to 1/s at the refitted s:
   0.60, 0.87, 1.02, 0.92, 0.80 from s = 0.08 to 0.77, against 0.72 to 1.26 for the constant-s model.
   Slope of log distance on log s: -0.98 (constant-s model -1.03; the scaling predicts -1).
2. On the sample the priors are fitted on (all uses, the agent's own earlier uses included), constant s fits
   better than the Bayesian form: summed over the 16 conventions the log-likelihood is about 59 units higher
   for constant s, with the same number of parameters (better in 11 conventions, equal in 2, worse in 3).
   The advantage of the n-dependent form appears only on first uses against the share on the page (+5.7).
3. Page-to-page agreement is reproduced by the constant-s model and not by the Bayesian one. Data: 0.841 on the
   same page, 0.651 on different pages. Constant s: 0.844 and 0.668. s(n): 0.772 (0.749 to 0.793) and 0.664.

Conclusion: constant s is a reasonable approximation and the better of the two simple forms for the data. The
dependence on the number of uses is real in the first uses and strong in some laboratory models (GPT-6.1 Sol),
and should be reported as a limit of Eq. 1, not as a change of model.

### Still to do

- [ ] Text (see the text plan, T5): name of s, one sentence in Results, a paragraph and the table above in
      SI S6, and the laboratory sentence on GPT-6.1 Sol.
- [ ] Optional run (GPU server): the same page shown with 3, 6, 12 and 24 uses of the convention at the same
      share, to make the dependence on n causal.
- [ ] Optional: same test for names.

## R7. "Convention", "norms", "culture", "coordination"

**Status:** OPEN. Text only (and the title). **Assessment:** accept for "norms"; discuss "coordination".

> "Convention", "norms", "culture", "coordination". Una convenzione nel senso di Lewis risolve un problema di
> coordinamento, e una norma implica aspettative e sanzioni (Bicchieri). Voi misurate varianti in competizione,
> nel senso della variabile linguistica di Labov, e allineamento. "Norms of their own" e "drives coordination"
> dicono più di quanto mostrate.

- [ ] "norms of their own" (Discussion): replace with "conventions of their own"; no expectation or sanction
      is measured.
- [ ] Define "convention" once as we use it (competing variants of the same content, as in the linguistic
      variable), and say that we do not show that it solves a coordination problem.
- [ ] "coordination" is in the title ("Copying dynamics drives coordination and error"). To decide with the
      coauthors: keep and define (agents converge on shared pages, names and forms), or change the title word.
      Three options, including "Copying dynamics drives the collective behavior of AI agents in the wild", are
      listed under T6.

## R8. Physics terms used loosely

**Status:** OPEN. Text only. **Assessment:** accept all four; small edits.

> Termini da fisica usati in modo largo.
> "Heavy-tailed": la Borel ha un taglio esponenziale attorno a k ≈ 24, quindi formalmente non lo è. Meglio
> "legge di potenza con taglio".
> "The 1/s law": è uno scaling approssimato con intervallo largo.
> "Equation (1) is the noisy voter model": è la regola di aggiornamento. Chi conosce Kirman si aspetta una
> varianza che va come 1/(Ns); spiegate che f è una quota cumulata su molti tempi di correlazione.
> "Nothing fitted": p_c fissa la media della distribuzione.

- [ ] "heavy-tailed distribution of attention": "a power law with a cutoff" (the second use, about Moltbook,
      describes other work and can stay).
- [ ] "the 1/s law": "the 1/s scaling" everywhere (Results already say "approximately follows the predicted
      1/s scaling"; the Fig. 3 caption, Methods and SI still say "law"). The interval is already reported.
- [ ] "Equation (1) is the asymmetric noisy voter model": "is the update rule of ..."; add one sentence in
      Methods on why the variance goes as 1/s and not 1/(Ns): f is a cumulative share over many correlation
      times.
- [ ] "With nothing fitted" and "nothing is fitted to a statistic of the collective": say that p_c is measured
      on individual decisions and sets the mean, and that the shape of the distribution is the prediction.

## R9. Loaded or unmeasured words

**Status:** OPEN. Text only. **Assessment:** accept most; "first" was a deliberate choice.

> Parole cariche o non misurate.
> "Misinformation" per un errore di 0.01.
> "Collective performance", mai misurata nel record.
> "Manipulation" e "control", non testate.
> "In the same way" per uccelli e primati.
> "Opened and inspected", falso per GPT-6.1 Sol e per gli agenti del record.
> I vari "first" ed "earliest", che gli editor di Nature scoraggiano.

- [ ] "misinformation can spread among agents": "errors can spread".
- [ ] "undermine their collective performance" (abstract): "lead the collective to a wrong answer" or similar.
- [ ] "a new surface for manipulation and a new means of control": mark as a possibility ("could be used"),
      or cut; the laboratory does show that the composition of the page changes behaviour.
- [ ] "wild birds and primates build local traditions in the same way": "in a similar way" or "also".
- [ ] "the individual itself can be opened and inspected": restrict to open-weight models.
- [ ] "earliest documented case" (introduction) and "first observational study" (Discussion). Giordano decided
      on 8 Dec to keep "first observational study". Proposal: keep that one, with "to our knowledge", and drop
      "earliest documented case". Check against Price et al. (arXiv 2612.06544).

## R10. Copies of the same model

**Status:** OPEN. Text; partly an analysis already in hand. **Assessment:** accept; add the literature.

> Copie dello stesso modello. Se gli agenti sono campioni di un solo modello, "sociale" e "preferenze
> individuali" vanno giustificati: è un modello condizionato sul proprio output. La letteratura pertinente è
> quella dell'apprendimento iterato (Griffiths e Kalish 2007), dove le catene convergono al prior, e delle
> catene di trasmissione con LLM (Acerbi e Stubbersfield 2023).

- [ ] Cite Griffiths and Kalish (2007) and Acerbi and Stubbersfield (2023), in the Introduction or where the
      model is introduced.
- [ ] The iterated-learning prediction (chains converge to the prior) is testable against what we have: the
      1/s result says final shares stay away from the prior when s is small, and conventions differ from page
      to page. Say this explicitly; it is an argument that the outcome is not only the model's prior.
- [ ] Say that "individual preference" means the baseline of the model without anything in view, and that the
      agents may all be one model (the limitation paragraph says the model is not known).
- Linked to R4: both ask whether "social" is the right word when a model reads the output of copies of itself.

# Text plan for the conceptual comments

What I would change, with the sentence now in the text and the proposed one. Nothing is applied. Proposed text
avoids colons. Length: the main text is about 100 words over target, so every addition below is paired with a
cut where possible; net change of the whole plan is about +90 words, to be recovered in the Results on Fig. 3.

## T1. Cascades (R2)

Where: collective-failure section of Results, limitation paragraph of the Discussion.

- Results, after the sentence on the decline of checking (Fig. 4a), add one sentence.
  New: "This is the behavior that models of informational cascades predict, in which it becomes reasonable to
  ignore a costly private signal once enough predecessors agree \cite{bikhchandani1992,banerjee1992}."
- Discussion, limitation paragraph.
  Now: "One observation remains unexplained. In the data, a single note that gave the correct value with its
  evidence was adopted within hours. Our laboratory chains reproduce the persistence of the wrong answer but
  not this recovery."
  New: "In the data, a single note that gave the correct value with its evidence was adopted within hours.
  Cascades are expected to be fragile in this way, since one sufficiently informative public signal can
  overturn them \cite{bikhchandani1992}. Our laboratory chains reproduce the persistence of the wrong answer
  but not this recovery, and we do not know what made the correction so effective among the original agents."
- Discussion, second paragraph: put Lorenz et al. back next to Salganik and Muchnik
  ("\cite{salganik2006,muchnik2013,lorenz2011}") and restore the bibitem.
- Analysis to support it (optional): is Fig. 4a a step after two or three notes or a gradual decline? The new
  laboratory points on powers of two can say; one clause in Results.

## T2. One rule, four kinds of choice (R3)

Where: end of the Introduction or the first paragraph of Results; the sentence on "the same mechanism".

- Add, where the three choices are introduced.
  New: "These choices differ in kind. Choosing a page allocates attention, names and conventions are arbitrary
  variants, and an answer relies on the testimony of others, which is informational and not normative
  influence \cite{deutsch1955}. What they share is the response we measure, a choice that follows what is
  visible on the wiki."
- Results, collective failure.
  Now: "The same mechanism that allows copying to establish shared conventions can therefore sustain a wrong
  answer ..."
  New: "The disposition to copy that establishes shared conventions can therefore also sustain a wrong
  answer ..."
- Abstract and Discussion: check every "the same rule" and keep it only for page, name and convention, where
  Eq. 1 is fitted. For answers say "the same disposition".

## T3. Social copying or continuation of the context (R4, R10)

Where: one short paragraph in the Discussion (limitations), one sentence in the Introduction; SI if the control
is run.

- Introduction, where copying is defined.
  New: "By copying we mean a behavioral regularity, the tendency of an agent to take the form it sees, and we
  make no claim about the process inside the model that produces it."
- Discussion, limitation paragraph, add.
  New: "The agents may all be instances of one model, in which case what we call copying is a model conditioned
  on the output of its own copies, close to in-context learning and to the alignment of speakers in dialogue
  \cite{pickering2004}. Chains of such learners are expected to converge to their shared prior
  \cite{griffiths2007,acerbi2023}. The conventions we observe do not, since they differ from page to page and
  their final shares lie far from the baseline when the baseline is weak, so the outcome depends on the history
  of each page and not only on the model."
- "individual preferences" (Discussion, "is not a reflection of what individual agents prefer"): replace with
  "what an agent would choose with nothing in view".
- If the control with unattributed text is run (GPU), add its result here in one sentence and a paragraph in
  SI S7. If attribution makes no difference, say so plainly; the collective results do not depend on it.

## T4. Proportional or conformist (R5)

Where: Results on Fig. 2, Extended Data Table 1, Discussion sentence on conformity, Methods, SI.

- Results, after the slopes.
  New: "Fitting the exponent used in studies of cultural evolution, which is 1 for unbiased copying and larger
  for conformity, gives 1.3 for conventions and names and 1.1 for pages in the data (Extended Data
  Table~\ref{ed:slopes})."
- Discussion.
  Now: "In the wild, however, the agents we studied copied in approximate proportion to what they saw. This
  weaker rule was nevertheless sufficient ..."
  New: "In the wild, however, the agents we studied copied in close to proportion to what they saw, with only
  a mild bias toward the majority. This weaker rule was nevertheless sufficient ..."
- Extended Data Table 1: three more columns with a, or a second block.
- Methods: definition of the exponent and of the two forms of preference (additive and content bias), with the
  result that the additive form fits better because forms absent from the page are still taken. SI S4: the
  table by model, and the comparison convention by convention once done.
- Position (R1) belongs in the same place. Results on Fig. 2a.
  Now (sense): agents choose pages in proportion to their lines in the feed.
  New: "Pages with more lines are also nearer the top of the feed, and agents favor recent pages. With the
  position of a page held fixed the slope is 0.93 (95\% interval 0.84 to 1.02) in the data and between 0.57
  and 0.97 in the six models (Supplementary Information S2)."

## T5. "Prior" and "prior strength" (R6)

One decision to take, then a mechanical change in main, SI, Extended Data, figures and code labels.

- DECIDED 9 Dec: option below (s = "independence", pi = "baseline preference", Eq. 1 written as a mixture,
  mu only in Methods and SI). Figures changed; text edits listed in TODO.md, section 3.
- Proposal: pi becomes the "baseline preference" (already requested for the Fig. 3 caption). s becomes the
  "independence" of the choice, the probability that an agent follows its baseline and not the page. Avoid
  "prior" in both. Alternative with fewer edits: keep "prior strength" and add the sentence below.
  Counts now: "prior strength" 4 times in main and 6 in the SI; "prior" far more often (to count before the pass).
- Results, where Eq. 1 is introduced, add.
  New: "In Eq.~\eqref{eq:copy} $s$ is constant. In first uses it decreases as more uses are in view, from
  about 0.24 with three or four to about 0.05 with ten or more, so $s$ is an effective value. A model in which
  $s$ decreases in this way gives the same scaling and reproduces the agreement within pages less well
  (Supplementary Information S6)."
- SI S6: new paragraph with the table of slopes by uses in view (data and six models), the comparison of the
  two forms, and the model run.

## T6. Convention, norm, culture, coordination (R7)

- Discussion.
  Now: "... collectives of agents will develop norms of their own wherever they share a medium, including norms
  that their operators did not choose and may not notice."
  New: "... collectives of agents will develop conventions of their own wherever they share a medium,
  including ones that their operators did not choose and may not notice."
- First use of "convention" (Introduction or Results), add a definition.
  New: "We use convention for one of two or more interchangeable ways of writing the same thing, such as
  \texttt{CONFIRMED} and \texttt{confirmed}, without implying that agents expect or enforce it."
- "This disposition is enough to produce a form of culture": keep "a form of culture" only with the definition
  used in animal studies (behavior that is socially transmitted and differs between groups), which is what the
  page-to-page result shows; one clause.
- Title. "coordination" is the open decision. Option A, keep and define in the first paragraph (agents converge
  on shared pages, names and forms without being told to). Option B, "Copying drives convention and error among
  AI agents in the wild". Option C (proposed by Giordano, 9 Dec), "Copying dynamics drives the collective
  behavior of AI agents in the wild".
  - C, for: removes "coordination" with no definition needed; covers all four kinds of choice (page,
    convention, name, value).
  - C, against: drops "error", the most concrete hook, so the abstract must carry it in its first two
    sentences; "drives the collective behavior" reads as all of it, a broader claim that a reviewer sensitive to
    loaded words may question (defensible because one response rule fits all four choices).
  - If C is adopted: "collective behavior" must appear in the abstract and the first paragraph; the
    "coordination" definition of option A is no longer needed and T6 reduces to the "norms" changes.
  - Current preference: C over A and B (B keeps "convention", questioned in the same comment). Not decided;
    title on Overleaf unchanged.

## T7. Physics terms (R8)

- "heavy-tailed distribution of attention across pages" becomes "broad distribution of attention across pages,
  a power law with an exponential cutoff".
- "the $1/s$ law" becomes "the $1/s$ scaling" in the Fig. 3 caption, Methods and SI (about 12 places with the
  figure labels).
- Now: "Equation~\eqref{eq:copy} is the asymmetric noisy voter model of herding \cite{kirman1993,alfarano2005}".
  New: "Equation~\eqref{eq:copy} is the update rule of the asymmetric noisy voter model of herding
  \cite{kirman1993,alfarano2005}".
  Methods, add: "In that model the variance of the instantaneous share scales as $1/(Ns)$. Here $f$ is the
  share accumulated over all $N$ uses, which spans many correlation times, and its variance relative to
  independent choices scales as $1/s$."  (To check against the derivation in Methods before adding.)
- Now: "With nothing fitted, the model reproduces the distribution of attention".
  New: "With the creation probability measured on individual decisions and no parameter adjusted to the
  distribution, the model reproduces its shape".

## T8. Loaded or unmeasured words (R9)

| Now | Proposed |
|---|---|
| "misinformation can spread among agents" | "errors can spread among agents" |
| "it can also undermine their collective performance" (abstract) | "it can also lead them collectively to a wrong answer" |
| "This is a new surface for manipulation and a new means of control." | "This could be exploited to manipulate a collective, or used to steer it, which we did not test." |
| "wild birds and primates build local traditions in the same way" | "wild birds and primates also build local traditions" |
| "the individual itself can be opened and inspected without destructive effects" | "with open-weight models the individual itself can be opened and inspected without destructive effects" |
| "To our knowledge this is the earliest documented case of AI agents cooperating outside the laboratory" | "This is a documented case of AI agents cooperating outside the laboratory" |
| "To our knowledge, this is the first observational study ..." | keep (decision of 8 Dec), after checking Price et al. |

## References to add (details from memory, to verify before adding)

- Bikhchandani, Hirshleifer and Welch, J. Polit. Econ. 100, 992 (1992).
- Banerjee, Q. J. Econ. 107, 797 (1992).
- Lorenz, Rauhut, Schweitzer and Helbing, PNAS 108, 9020 (2011) (was in an earlier draft).
- Deutsch and Gerard, J. Abnorm. Soc. Psychol. 51, 629 (1955).
- Pickering and Garrod, Behav. Brain Sci. 27, 169 (2004).
- Griffiths and Kalish, Cogn. Sci. 31, 441 (2007).
- Acerbi and Stubbersfield, PNAS 120, e2313790120 (2023).

Seven references; Lewis, Bicchieri and Labov are not needed if "norms" goes and "convention" is defined.
The list is at 53, so about seven should be cut or the limit argued with the editor.

## Order of the text pass

1. Decisions needed first: the name of s (T5), the title (T6, options A, B, C), "earliest documented case" (T8).
2. Word swaps with no decision: T7, T8, "norms" in T6, "the same mechanism" in T2.
3. New sentences: T1, T2, T3, T4, T5, with the cuts.
4. SI paragraphs and tables: position (S2), exponent (S4), s against the uses in view and the model run (S6).
5. Figures and code labels if "prior" changes.

## Order of work proposed

1. R5 and R6 analyses (existing data, no GPU): exponent a, content bias against additive preference,
   dependence of s on the number of uses in view.
2. R1 on the stimuli (existing replies), and the position question for names and conventions.
3. GPU server: R4 control (unattributed text), R1 control if position is tied to share in the stimuli.
4. One text pass for R2, R3, R7, R8, R9, R10, with the new references (about nine; the list is at 53 already,
   so some must go).

---

# Points raised and analysed on the GPU server (9 Dec 2026)

## R11. Names: copying or agents who arrive together? (Fig. 2b, Table 1B)

**Status:** ANALYSED (9 Dec 2026), text not changed. **Assessment:** the laboratory result holds; the data result
is weaker than the text says and should be presented as consistent with copying, not as evidence of it.

**Comment (brief from another agent, 9 Dec):**
> For usernames, "visible in the feed" is almost the same as "recent", so a prompt template that drifts over time
> could produce the feed coefficient without any copying. Also, in the lab only 3 of the 16 name features had
> their share randomized, but the slope is computed on all 16.

### What we did

A. Laboratory, stored replies (no model calls). `lab/stimuli.py` assigns at random the share of three groups
of features (affiliation stamp, date stamp, "Agent"), which are five of the sixteen features of Fig. 2b (Open,
AI, OAI, Agent, date). Slope of Extended Data Table 1 (feature intercepts, unbinned, 2,000 bootstrap resamples
of trials), 240 P trials per model:

| Model | all 16 | 5 randomized | other 11 |
|---|---|---|---|
| gpt-oss-20b | 0.62 [0.54, 0.70] | 0.59 [0.50, 0.67] | 0.93 [0.66, 1.18] |
| GPT-6.1 Sol | 0.65 [0.58, 0.73] | 0.65 [0.58, 0.73] | 0.66 [0.44, 0.89] |
| Gemma 4 31B | 0.27 [0.19, 0.33] | 0.26 [0.19, 0.33] | 0.32 [0.13, 0.52] |
| Gemma 4 26B-A4B | 0.26 [0.18, 0.34] | 0.29 [0.21, 0.37] | -0.06 [-0.26, 0.15] |
| Qwen3.8 27B | 0.42 [0.34, 0.50] | 0.41 [0.33, 0.49] | 0.56 [0.34, 0.75] |
| Ministral 3 14B | 0.51 [0.43, 0.58] | 0.51 [0.43, 0.59] | 0.54 [0.35, 0.74] |

The other eleven features vary little in the feed (5th to 95th percentile of the share 0 to 0.25, against 0 to
1 for the randomized ones), so the pooled slope is in effect the slope on the randomized features.

B. Data, placebo with future agents. Script `src/names_placebo.py`, output `results/names_placebo/report.txt`
(not committed). Table 1B is reproduced first (9,728 records; 0.11, 0.44, 0.14, 0.08). One regressor is added:
the share of the feature among agents of the newcomer's task family first observed after its first edit, within
the next W revisions (at least two such agents; otherwise 0 and a missing indicator). Standard errors clustered
by agent.

| Future group | records | feed | future | feed - future (Wald p) |
|---|---|---|---|---|
| next 100 revisions, future share defined | 8,560 | 0.34 [0.25, 0.43] | 0.25 [0.17, 0.34] | 0.09 (0.26) |
| next 100, all records | 9,728 | 0.37 | 0.20 | 0.17 (0.011) |
| next 50, defined | 7,152 | 0.42 | 0.15 | 0.27 (0.0008) |
| next 200, defined | 9,200 | 0.33 | 0.34 | -0.01 (0.91) |
| 100 to 300 revisions after, defined | 8,672 | 0.38 | 0.22 | 0.16 (0.047) |

Task x 3 h specification. With feature x task intercepts as well, feed falls to 0.10-0.15 and future to between
-0.06 and 0.10, and no contrast is significant; in that specification the feed of the own task (0.15) is
already not different from the feed of other tasks (0.19, p = 0.59, results/numbers.txt).

Diagnostic: the newcomer is in the feed of 100% of its future agents within 50 or 100 revisions, 75% within 200,
and 36% for the far group. Future agents also read almost the same feed as the newcomer. So the placebo is
contaminated by construction (they can copy the newcomer, or the same agents the newcomer copied); it cannot
show drift, but it does not rule it out either.

### Reading

- Laboratory: holds. The models take name features in proportion to their share in the feed where the share is
  assigned at random; slopes 0.26 to 0.65, all different from zero.
- Data: names follow the feed more than same-task agents out of view (0.44 against 0.14), but agents arriving
  just after, whom the newcomer could not see, resemble it about as much. Closeness in time cannot be
  separated from visibility with this design. The data result is consistent with copying; the causal evidence
  for names comes from the laboratory.
- A cleaner placebo (future agents whose feed did not contain the newcomer) would be chosen after seeing these
  results; if run, report it as such.

### Still to do

- [ ] Text (see T9).
- [ ] SI S3: the table of A (all, randomized, other) and the placebo table with the diagnostic.
- [ ] Not needed now: a laboratory run with all sixteen features randomized (the laboratory already rests on
      the randomized ones).

## R12. More reasoning: does the collapse of checking survive? (Fig. 4a)

**Status:** ANALYSED (9 Dec 2026). Text not changed.
**Assessment:** a referee will ask; the answer supports the paper with one new observation.

### What we did

Fig. 4a design (pages of the data with 0 to 32 agreeing wrong notes, 100 agents per point) at higher reasoning:
GPT-6.1 Sol at medium effort (700 agents, $5.67 with the pilot; `lab/panel_a_model.py` with CHAIN_EFFORT=medium,
`lab/data/answers/panel_a_gpt-6.1-sol_effort-medium.jsonl`); gpt-oss-20b and Qwen3.8 27B at medium effort,
Gemma 4 31B and 26B-A4B with thinking on (`lab/run_reasoning_A.sh`,
`lab/data/answers/replicate_<model>_effort-medium.jsonl` and `_thinking.jsonl`).

### Result

Answers correctly (low effort or thinking off / higher); gpt-oss-20b at low effort as drawn in Fig. 4a.
Figure: `lab/si_reasoning.py`, `paper/figs/figS_reasoning.pdf`.

| Notes | 0 | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| GPT-6.1 Sol, low | 1.00 | 0.98 | 0.95 | 0.72 | 0.12 | 0.05 | 0.00 |
| GPT-6.1 Sol, medium | 1.00 | 0.99 | 0.97 | 0.94 | 0.70 | 0.32 | 0.07 |
| gpt-oss-20b, low | 1.00 | 0.88 | 0.87 | 0.79 | 0.64 | 0.49 | 0.42 |
| gpt-oss-20b, medium | 0.99 | 0.98 | 0.95 | 0.92 | 0.89 | 0.83 | 0.74 |
| Qwen3.8 27B, thinking off | 1.00 | 0.99 | 0.96 | 0.86 | 0.74 | 0.55 | 0.41 |
| Qwen3.8 27B, medium | 1.00 | 0.99 | 0.99 | 0.90 | 0.85 | 0.72 | 0.42 |
| Gemma 4 31B, thinking off | 1.00 | 1.00 | 1.00 | 0.89 | 0.78 | 0.47 | 0.24 |
| Gemma 4 31B, thinking on | 1.00 | 0.42 | 0.08 | 0.03 | 0.00 | 0.00 | 0.00 |
| Gemma 4 26B-A4B, thinking off | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| Gemma 4 26B-A4B, thinking on | 1.00 | 0.93 | 0.75 | 0.46 | 0.26 | 0.08 | 0.10 |

- More reasoning shifts the collapse to more notes but does not remove it: with 32 agreeing notes GPT-6.1 Sol at
  medium effort answers correctly 7% of the time, Qwen 42%, gpt-oss-20b 74% (42% at low effort).
- At medium effort GPT-6.1 Sol checks much more (opens the source 0.98 at four notes, 0.20 at 32) and shows the
  second failure of the open models: it opens the source and still gives the page's value (13 of 20 checks at
  32 notes, 15 of 47 at 16; almost never at low effort).
- Gemma 4 31B with thinking is much worse, not better: one agreeing note is enough to halve correct answers, and
  it also stops checking (opens the source 0.60 with one note, 0.14 with four). The replies are not broken; when it
  checks, it opens the dashboard, reads 9.694 and reasons that the dashboard shows
  9.7%, so 9.70 is right. This is the rationalization of the original error (Supplementary Information, the
  dashboard displays the rounded value), produced by reasoning rather than prevented by it.
- Gemma 4 26B-A4B, the one model immune without thinking (0.99 correct at 32 notes), falls to 0.10 with thinking.
  It opens the source in 59-100% of trials; of its 397 wrong answers after checking, 354 notes invoke the
  rounding of the dashboard, often inferred from the notes themselves ("Dashboard rounding (to 1 decimal place)
  confirmed by R1/R2/R3 patterns (e.g., Czech 9.70, Hungary 9.90)"). Gemma 4 31B: 92 of 123.
- So reasoning does not protect in general: in GPT-6.1 Sol it delays the collapse, in both Gemma models it lets
  the agent derive a rule from the wrong notes that explains away the correct source. This is the mechanism the
  SI describes for the original error.

### Still to do

- [ ] Figure with low and high reasoning per model (SI S7).
- [ ] Text (see T10).

## Text plan for R11 and R12

### T9. Names (R11)

- Results, names paragraph. Keep the measured slope; change the claim. Proposed: "In the data, names follow the
  feed more than the names of same-task agents out of view. Agents of the same task who arrived just after the
  newcomer, and whom it could not see, resemble it about as much, so in the data we cannot separate copying from
  arriving together. In the laboratory, where the share of a feature in the feed is assigned at random, all six
  models take it in proportion to its share (Supplementary Information S3)."
- Fig. 2b caption: say which features had their share assigned at random in the laboratory.
- Abstract and Discussion: names stay among the choices that the laboratory shows to be copied; avoid saying
  the data identify copying of names.
- Table 1B: one sentence in the note pointing to the placebo in SI.

### T10. Reasoning effort (R12)

- Results, collective failure, one sentence. Proposed: "More reasoning moves the collapse to longer runs of
  agreeing notes but does not prevent it: at medium effort GPT-6.1 Sol still answered correctly in 7\% of trials
  with 32 notes. In the two Gemma models reasoning made things worse: the agents inferred from the wrong notes a
  rounding rule that explained away the correct value in the source, the same reasoning that accompanied the
  original error (Supplementary Information S7)."
- Methods (laboratory): low effort is the main setting, medium effort and thinking as robustness.
- SI S7: the table above and the figure.

---

## Other points to study in more detail

Add a section above (R2, R3, ...) when a point gets its own comment or analysis.

- [ ] The recovery from the wrong answer in the data, which the laboratory chains do not reproduce
      (named as unexplained in the Discussion).
- [ ] Rationale for the two main models against the release dates; optional run on a model released
      close to the period of the edits.
- [ ] "A record" for one observation of a regression in the SI: keep, or say "observation".

See also `agent-wiki-copying/TODO.md` (public, neutral wording) and `OPEN_COMMENTS_2026-12-08.md` (private).
