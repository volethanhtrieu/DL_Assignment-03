# Assignment 3 - Milestone 3

## Evaluation and final reporting

This milestone presents held-out test evaluation, fusion ablation,
inference efficiency, gate analysis and qualitative error analysis
for the five-class CrisisMMD multimodal classification task.

The `filtered_original` dataset protocol contains 6,001 training,
986 development and 951 test pairs. Its equivalence to the original
agreed-label archive is unverified.

## Public-review report

- `CO3133_A3_M3_Public_Review.pdf`: 12-page report revised 1 December 2026.
- `CO3133_A3_M3_Public_Review.tex`: editable LaTeX source.
- `figures/`: the seven figures required by this public-review source.
  The qualitative figure contains text-only summaries and predictions,
  with no source crisis images or verbatim tweets.

Build from this directory with Tectonic:

```powershell
tectonic "CO3133_A3_M3_Public_Review.tex"
```

The source requests the standard TeX Gyre Termes and Latin Modern Math
font files explicitly. Tectonic may fetch missing standard packages/fonts
on its first build. XeLaTeX can also compile the source where those fonts
and the listed LaTeX packages are installed; run it twice to resolve references.

The nine-field M3 AI disclosure is included in the report. The consolidated
M1-M3 and document-finalization records are in the repository `AI_USAGE.md`.

## Existing presentation (retained unchanged)

- `CO3133_A3_M3_Slides.pdf`: the pre-existing original M3 presentation PDF.
- This finalization package does not replace, rename, or overwrite that file.
- The optional public-safe slide variant prepared during document review is
  excluded from this applied package at the student's request.

The original presentation includes crisis-related media. Confirm applicable
rights and privacy permissions before any further public redistribution.

## Publication and media context

The retained publication record identifies Assignment 3 repository commit
`26444f5` on 19 November 2026. That historical record does not establish
deployment of this revision, completed student review, instructor approval
or LMS submission.

The original internal presentation and crisis-media galleries have unresolved
rights/privacy clearance. They are excluded from the public report build
assets supplied with this revision. The finalization does not alter or delete
the pre-existing presentation files. On 1 December 2026, anonymous YouTube
metadata for `https://youtu.be/C8MewWBrFtY` returned HTTP 200, playability
status `OK`, a public (not private or unlisted) video, the title
`CO3133-Semester-261 - Group Goat - Assignment 3` and a duration of 22m32s.
The full recording and participation by all members were not independently
reviewed. Hosted Gradio deployment is not independently established here.

## Reproducibility

M3 source remains under `m2m3/m3/`, with selected aggregate results under
`results/m3/`. Six M3 trained-head checkpoints under `artifacts/m3/` and
nine reused M2 checkpoints under `artifacts/m2/` support the recorded results.
Per-seed test metrics and the original experimental evidence hashes remain
under `results/m3/test/` and `docs/m3/SHA256SUMS.txt`.

The report tables and figure bytes preserve the saved results. No training,
new timing benchmark or independent GPU reproduction was performed for this
document revision. The original evidence hash list is preserved; it is not
a checksum list for the newly compiled report.
