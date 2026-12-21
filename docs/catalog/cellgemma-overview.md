## Perturbation Prediction with CellGemma

[CellGemma](https://huggingface.co/google/cellgemma-e4b) is a Google DeepMind model
(Apache-2.0) that predicts how a cell's transcriptome responds to a perturbation — a drug,
a CRISPR knockdown or activation, a cytokine, or a clinical treatment. Cirro is not
affiliated with, endorsed by, or sponsored by Google.

Four pipelines package it. They are listed separately below because each is run on its own,
but they are designed to be used together, and which ones you need depends on what you are
trying to find out.

!!! warning "Research use only"
    These predictions are hypotheses to prioritise experiments, not evidence. Nothing here
    is validated for clinical or diagnostic use.

### How a prediction is made

A prediction always answers a comparative question: *given these unperturbed cells, what
changes if I apply this perturbation?* So every run needs two things — a **control profile**
describing the starting state, and a **description of the perturbation**.

The model works in two stages, and the distinction matters when you read the output:

1. **The model writes a ranked list of genes**, marked up or down, most-changed first. It
   does not produce expression values. Position in the list is the signal: a gene near the
   top is predicted to change more than one near the bottom.
2. **A decoder turns ranks into expression estimates.** This is a small network trained per
   dataset, bundled with the pipeline. It is what converts "ranked third, upward" into a
   number you can compare against measured data.

Because the model's own output is a ranking, the length of that ranking is a real setting
rather than a formatting detail, controlled by *Maximum Generated Tokens*. A gene the model
never reached is reported the same way as a gene it considered and left unchanged, so a
short list makes "no effect" and "not reached" indistinguishable.

The model usually fills whatever budget it is given, so this setting mostly decides how deep
the ranking goes rather than whether it is complete. A weak perturbation can finish in a few
genes instead, so a short list does not by itself mean the budget was too small; the
`frac_truncated` column in `screen_ranking` says which happened. The default reaches roughly
the top 4,000 of about 12,000 genes, which is far
past the point where a gene has an effect worth acting on. It is also the highest value
the form offers, and matches Google's own evaluation setup; the lower settings run
faster for a first pass, because more predictions fit on the GPU at once.

!!! tip "Compare perturbations on the residual, not on total change"
    Every dataset carries a mean shift shared by all of its perturbations, so the total
    predicted change is dominated by that shared component. Two mechanistically unrelated
    drugs can look similar on total change and completely different on the residual. The
    tables rank on the residual for this reason — use those rankings rather than computing
    your own comparison from the absolute predicted expression.

### How the four pipelines relate

![How the four CellGemma pipelines chain together, and where each input comes from](/img/cellgemma/cellgemma-processes.svg)

| Pipeline | Takes | Produces | GPU |
|---|---|---|---|
| **Build Control Profiles** | A count matrix — Cell Ranger, nf-core/scrnaseq, Azimuth or an `h5ad` | Control profiles | No |
| **Predict Perturbation Responses** | Control profiles, plus a table of perturbations | Predictions, tables, a report | Yes |
| **Evaluate Against Observed Data** | A count matrix in which the perturbation was measured | Accuracy scores | Yes |
| **Train Expression Decoder** | A count matrix covering many perturbations | A decoder, usable by the two above | No |

Both **Build Control Profiles** and **Train Expression Decoder** start from the same kind of
count matrix you already have in Cirro, so either can be the first thing you run.

**Build Control Profiles** turns your own unperturbed cells into the baseline the model
predicts against. It runs on CPU and reports gene coverage and QC, so you can see whether
your data is suitable before spending GPU time.

**Predict Perturbation Responses** is the main pipeline. It takes a control profile and a
table of perturbations, and produces ranked genes, expression estimates and a browsable
report. This is the only one of the four that needs a GPU.

**Evaluate Against Observed Data** answers a different question: *should I trust this model
on my system?* Give it a dataset where you already measured the perturbation, and it
predicts and scores itself against what actually happened. Note that it does **not** take
the output of Predict — it works from observed data directly and generates its own
predictions internally, so you can run it before ever running Predict.

**Train Expression Decoder** is for when the bundled decoders do not fit your system. It
trains a decoder from your own observed data, which you then supply to Predict or Evaluate.
It needs a dataset with many perturbations, not just one, because it learns the relationship
between rank and effect size rather than the effect of any particular perturbation.

### Where to start

| If you want to… | Start with | You will need |
|---|---|---|
| Predict responses in your own cells | **Build Control Profiles**, then **Predict** | Unperturbed cells from your system |
| Try the model without your own cells | **Build Control Profiles** on a public dataset, then **Predict** | A public single-cell dataset |
| Find out whether to trust it on your system | **Evaluate** | A dataset where the perturbation was measured |
| Fix poor accuracy on an unusual system | **Train Expression Decoder** | Observed data covering many perturbations |

### Setting up a run

Two things make the forms easier to read.

**Every picker is already filtered.** The count-matrix pickers show only single-cell datasets —
Cell Ranger, nf-core/scrnaseq, Azimuth or an `h5ad`. *Control Profiles* shows only **Build
Control Profiles** runs. *Custom Decoder Folder* shows only **Train Expression Decoder** runs.
You are picking a previous run, not hunting for a file, and a picker with nothing in it means
the upstream run does not exist yet rather than that you are looking in the wrong place.

**The decoder is the thread.** A control profile is normalised to one decoder's library depth
and gene list, so profiles built for `tahoe` cannot be used with a `k562` run. Whatever decoder
you intend to predict with, choose it when you build the profiles and choose the same one
again when you predict. A mismatch is caught at the start of the run, not silently.

**To predict responses in your own cells**

Two runs, in this order.

**1. Build Control Profiles.** Pick your count matrix under *Single-Cell Counts*. Tick the
decoder you intend to predict with under *Expression Decoders*. Set the control filter to the
`obs` column and value that mark your unperturbed cells — for example column `treatment`,
value `DMSO`. Leave *Group By* empty for one pooled profile, or set it to a column such as
`cell_line` for one profile per level. Check the QC report before going on: it reports gene
coverage and cells per profile, and it is far cheaper than finding out after a screen.

**2. Predict Perturbation Responses.** Fill in *Perturbations*, one row per thing you want
predicted. Choose the same decoder again under *Expression Decoder*. Under *Control Profiles*,
pick the dataset the first run produced. Set *Readout Genes* to the symbols you care about —
the first one orders the screen.

**To check the model against data you have already measured**

One run, and it needs none of the others. **Evaluate Against Observed Data** takes a single
`h5ad` holding both arms — your control cells and your perturbed cells together — and builds
its own controls and its own predictions from it.

Point *Observed Perturbation Screen* at that file, set *Perturbation Column* to the `obs`
column naming the perturbation and *Control Value* to the value marking the control arm, then
fill in the label mapping so each observed label is matched to the perturbation it represents.
Nothing else is required.

**To train a decoder first**

Only when the bundled decoders do not fit your system, and **Evaluate** is how you find that
out. **Train Expression Decoder** takes one screen covering many perturbations and writes a
decoder folder. Afterwards, supply that folder as *Custom Decoder Folder* in **Build Control
Profiles** and again in **Predict** — profiles must be built for the custom decoder too,
exactly as they must for a bundled one.

If you are new to the model, run **Evaluate** on something you have already measured before
running a large screen. It is the only one of the four that tells you how far the
predictions can be trusted in your hands, and it is cheaper than discovering the answer from
a screen.

### What accuracy to expect

Google reports that the model beats a mean-shift baseline across 32 held-out splits, with
correlations ranging from about 0.16 on the hardest unseen-perturbation tasks to about 0.74
where both genes of a combination were seen in training. Those are the model author's
figures; no independent benchmark has been published. Accuracy also depends on how close
your system is to the training data, which is what **Evaluate** exists to measure.

One practical finding: the control profile matters more than it might appear. A control
built by pooling cells in different biological states describes a state no real cell
occupies, and predictions made against it are measurably less stable. Build control profiles
from a coherent population — the filters on **Build Control Profiles** are there for this.
