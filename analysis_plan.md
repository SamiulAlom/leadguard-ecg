# Analysis plan: LeadGuard revision for Bioengineering (MDPI), manuscript bioengineering-4768791

Written 2026-12-14 (local), before any revision model was trained or any revision metric computed. The submitted study (60-epoch controlled arms, archived V1/B1, PTB-XL fold 10) is finished; its files are the saved Drive archive (read-only copy in `data/raw/drive/`). This plan covers the new work requested by the two reviewers.

**What was already known when this plan was written.** The 60-epoch results of the submitted paper (clean difference supervised gate minus attention -0.0012 [-0.0092, 0.0090]; six-stress mean 0.0035 [-0.0034, 0.0115]). The Chapman test partition and PTB-XL fold 10 have been inspected before. The equivalence margin below was therefore set after the 60-epoch results but before any extended run; the paper says so. **Georgia has never been opened in this project** (archive plan and code checked: no reference).

## 0. Source-metadata audit (done before this plan; no model)
Original Chapman-Shaoxing `Diagnostics.xlsx` (figshare 10.6084/m9.figshare.8360408.v2) has 10,646 rows, one per subject per the source paper. Record number JSnnnnn was compared with row nnnnn on sex, age, and the three rhythm labels. Formalised in notebook 01 (A1).

## 1. Data
- **Chapman**: 10,247 records, existing split and duplicate mask unchanged (7,167 / 1,534 / 1,533). 500 Hz raw (open S3 copy of the same records, verified by SHA-256 of the derived 100 Hz float32 waveform against the project's duplicate manifest); 100 Hz = `resample_poly(x, 1, 5)`.
- **PTB-XL 1.0.3**: fold 10 (2,198 ECGs, 1,904 patients) = previously inspected external test; fold 9 = adaptation set for the recalibration analysis only; all folds at 100 Hz for the signal-quality analysis (no diagnostic metric outside folds 9-10).
- **Georgia (G12EC, Challenge 2021 1.0.3)**: 12-lead, 500 Hz; keep records with exactly 10 s (5,000 samples), 12 leads and finite signals. Same seven SNOMED CT codes as Chapman, so no cross-vocabulary mapping. Evaluated **once**, in notebook 05, after models, thresholds and analysis code are frozen (hash of checkpoints and thresholds written before the Georgia labels are read). No patient identifiers are released: record-level intervals.
- **MIT-BIH Noise Stress Test Database**: records `bw`, `em`, `ma` (real ambulatory noise), resampled from 360 Hz.
- **PhysioNet/CinC Challenge 2011 set A**: 12-lead ECGs with human quality labels (acceptable / unacceptable).

## 2. Models and training
Arms as submitted: `attention` (w = softmax attention), `gate` (gate, no auxiliary loss), `gate_aux` (gate + lambda = 0.20). Same encoder, initial tensors, batch order and corruption stream within a seed; AdamW 1e-3, weight decay 1e-4, batch 128, float16 AMP, positive weights clipped 1-20, checkpoint = best validation macro AP.

**Extended protocol (E):** no practical epoch cap (safety cap 600), early stopping after 30 epochs without a validation improvement, plateau scheduler factor 0.5 with patience 10. Validation data only. A run that reaches the cap is reported as not converged.

| Block | Runs |
|---|---|
| T1 main | 3 arms x 10 seeds (17, 29, 41, 53, 67, 79, 97, 113, 131, 149) |
| T2 original rule, cap lifted | 3 arms x seeds 17, 29, 41 with the submitted patience 10 / scheduler patience 3, cap 600 |
| T3 auxiliary weight | lambda 0.05, 0.1, 0.5, 1.0 x first 5 seeds (0 and 0.2 come from T1) |
| T4 architecture x sampling rate | {shared-lead early pooling (= attention arm), shared-lead late pooling, joint-lead early pooling, joint-lead late pooling (= B1 residual network)} x {100, 500 Hz} x first 5 seeds (100 Hz attention from T1) |
| T5 per-lead deep control | residual trunk applied to each lead separately, pooled, then attention; 100 Hz, 5 seeds |
| T6 gate in the stronger backbone | shared-lead late-pooling network with attention / gate / gate_aux, 100 Hz, 5 seeds (attention from T4) |

500 Hz models use a first convolution with the same span and step in milliseconds (kernel 75, stride 10 instead of 15 and 2), so that feature-map length and receptive field in time are unchanged and only the input bandwidth differs.

## 3. Endpoints
**Primary:** clean seven-target macro AP on the 1,533 Chapman test records, `gate_aux` minus `attention`, T1, mean over 10 seeds.
**Equivalence margin:** +/-0.02 macro AP, about one tenth of the submitted gap between compact model and residual network (0.19) and no larger than the spread between seeds of one arm on validation (0.504-0.545). Equivalence is concluded only if the 90% interval lies inside the margin (two one-sided tests, 5%); a benefit only if the 95% interval is above zero.
**Uncertainty:** two-level bootstrap, 2,000 draws: seeds resampled with replacement (paired across arms) and test records resampled (patients on PTB-XL); for stresses also the corruption draws. A variance split (records, training seeds, corruption draws) is reported for the primary and stress contrasts.
**Secondary (Holm-adjusted within family, two-sided bootstrap p):** F1 mean of six submitted stresses; F2 each of the six stresses; F3 realistic-noise conditions; F4 Georgia macro AP; F5 PTB-XL fold 10 macro AP.
All other analyses are exploratory and labelled so.
**Metrics reported for every main model:** macro and per-target AUROC, AP, accuracy, sensitivity, specificity, PPV, NPV, F1, Brier; thresholds = validation F1 thresholds. Figures: ROC, confusion matrices, calibration.

## 4. Robustness
- Submitted battery with 10 corruption draws (31415-31424).
- **Not used in training:** real `em`, `ma`, `bw` noise added to 1, 3 or all 12 leads at SNR 12, 6, 0, -6 dB; right-left arm electrode reversal; intermittent contact loss (three 1-s flat segments in one lead); saturation (one lead clipped at +/-0.25 of its peak). SNR = mean square of the mean-removed lead over mean square of the mean-removed noise segment.
- **Aggregation weights:** for each arm and condition, weight of the corrupted lead before and after corruption (same ECG), ratio after/before, share of ECGs in which the weight falls, corruption score c.
- **Suppression of diagnostic information:** c and w in clean ECGs by target status; in particular c in true low-QRS-voltage ECGs vs others; change of target AP when the gate is switched off at inference in the supervised arm.

## 5. Real signal quality
- PTB-XL signal annotations (`baseline_drift`, `static_noise`, `burst_noise`, `electrodes_problems`): lead-level AUROC of c for annotated leads (cluster bootstrap by patient), and for comparison of two simple signal indices (high-frequency residual power; baseline power).
- PhysioNet 2011 set A: record-level AUROC of mean and maximum c for unacceptable vs acceptable, same simple indices.
- Diagnostic macro AP in PTB-XL fold 10 for records with and without any quality annotation, per arm.

## 6. External validation and recalibration
- X1 Georgia, frozen thresholds, no adaptation (confirmatory external estimate).
- X2 PTB-XL fold 10, frozen thresholds (exploratory; previously inspected).
- X3 **Separate adaptation analysis, not validation:** (a) prior-shift correction of probabilities with the target prevalence of the adaptation set (fold 9; Georgia: a fixed random 20% of records, evaluated on the other 80%); (b) per-target Platt scaling plus F1 thresholds fitted on the adaptation set. Report sensitivity, specificity, PPV, F1, Brier, calibration slope and intercept before and after. AP and AUROC are unchanged by monotone recalibration.
- Per-target analysis with support, AUROC, AP, AP/prevalence and intervals, for AVB1, IVCD, LQRSV and Q-wave in particular.

## 7. Labels
Three-state sensitivity analysis: positive; **uncertain** (target code absent but a related code present); negative (neither). Uncertain records are removed for that target and AP recomputed, for Chapman, PTB-XL fold 10 and Georgia. Related codes: AVB1: prolonged PR, second/third-degree or unspecified AV block. IVCD: any bundle-branch, fascicular block or pre-excitation. AF: atrial flutter. SB: unspecified bradycardia. ST: supraventricular tachycardia codes. LQRSV: none available. Q-wave: any myocardial-infarction code. Also: PTB-XL fold 10 restricted to records validated by a human; AVB1 and IVCD with statement likelihood below 100 treated as uncertain. Chapman SB/ST labels are compared with the measured ventricular rate in the source metadata.

## 8. Explanations (T1 arms, replaces the archived-V1 analysis)
- Lead attribution: absolute and signed gradient x input, integrated gradients (zero baseline, 32 steps), occlusion is the reference; also the model's own weights w and attention.
- Deletion effect relative to the exact mean over 12 leads, with three replacements: zero; **donor lead** (same lead of a random training ECG without the target); real `em` noise at -6 dB. All positive test ECGs; 10 seeds averaged within ECG; record or patient bootstrap.
- Model-randomisation check: 20 random initialisations per seed set plus cascading reinitialisation (head, attention/corruption heads, encoder); Spearman rank correlation of lead scores; trained-vs-trained correlation between seeds as reference. Because between-ECG amplitude differences among leads alone can produce rank agreement, the same correlation is also given for mean absolute amplitude per lead.
Interpretation rule fixed now: an attribution method is called unsupported if its rank correlation with random models is not clearly below its correlation between trained seeds, whatever its deletion result.

## 9. Order and freezing
01 data and metadata audit (CPU) -> 02 smoke test (1% data, 2 epochs, CPU) -> 03 training T1-T6 (T4) -> 04 internal, PTB-XL, quality and explanation analyses -> freeze file -> 05 Georgia -> 06 statistics, tables and figures (CPU). Georgia arrays are built in 01 without computing any label or signal summary beyond record counts, and read only in 05.
The submitted 60-epoch numbers are copied unchanged to `outputs/original/` and reported in the supplement.

## 10. Deviations
Recorded before any notebook of this revision was run:
1. **Georgia is not touched before the freeze (stricter than section 9).** Section 9 said the Georgia arrays would be built in notebook 01. They are now downloaded and built only in notebook 05, after the freeze file exists. Reason: no Georgia file is then present while models, thresholds and analysis code can still change. One Georgia header (E00001) and 24 signal files were fetched once only to measure download speed; no label or signal was analysed.
2. **Corruption draws for the realistic-noise conditions:** 5 draws (31415-31419); section 4 did not give a number. Arm reversal has no random part and is run once.
3. **Sampling-rate factor (T4) is a comparison of two specified configurations.** The 500 Hz first convolution keeps the 150 ms span and 20 ms step but has five times the coefficients, and its corruption draws are not paired with the 100 Hz draws. Differences are therefore reported as "500 Hz configuration vs 100 Hz configuration", not as the effect of bandwidth alone.
4. **PTB-XL labels:** `SVARR` (supraventricular arrhythmia, not a tachycardia code) was removed from the codes that make an ST label uncertain. The likelihood analysis of section 7 treats likelihood 0 as "unknown", as PTB-XL defines it, and is kept separate from the related-code analysis.
5. **Signal-quality annotations** that could be read only in part are not used in the lead-level analysis. Intervals for that analysis use 500 patient-bootstrap draws (260,000 leads per score).
6. **Safety cap and resumption:** runs may be paused and continued across sessions from a saved state; batch order and corruption are seeded per epoch, so a continued run equals an uninterrupted one on the same device.
7. **What the pooling factor means (T4).** The late-pooling networks contain the residual trunk and the early-pooling networks do not, so this factor changes pooling, depth and parameter count together. It is reported as "late pooling with a residual trunk". The deep per-lead control (T5) separates the parts: compact attention model vs deep per-lead encoder = added depth with leads still fused after time averaging; deep per-lead encoder vs shared-lead late pooling = fusing leads while the time axis is still present. The residual network also starts with one convolution and max pooling instead of the two-convolution encoder. No single factor is credited with the whole gap.
8. **Order of notebooks 04-06.** Notebook 06 runs twice from the same source: first on Chapman and PTB-XL only (internal run), then, unchanged, with Georgia added (final run). The freeze file is written at the end of the internal run and covers all Python sources, this plan, the run list, checkpoints, thresholds and the data and prediction lists. Notebook 05 verifies it before the first Georgia request. Reason: errors in the statistics code can be found and corrected before Georgia is opened, and not after.
9. **Georgia cohort.** Records are kept by the registered rule (12 leads, 500 Hz, 5,000 samples, finite signals), with leads reordered by name where needed. A record whose first samples disagree with its header is not used, because signal and header then do not belong together; a header checksum that differs is only counted and such records are left out in the sensitivity analysis. Records without a diagnosis field cannot be scored and are left out; their number is reported. Exact waveform copies stay in and form one resampling unit. A sensitivity analysis keeps one record per group of copies (none if their labels differ) and removes records without any signal. The 20% adaptation records are drawn as resampling units before any label is read.
10. **Undefined values.** A metric without positives, negatives or predicted positives is undefined, not zero. Bootstrap replicates that use an undefined value are dropped; no interval is given if fewer than 95% of the replicates are defined. Macro values average the targets defined for every seed, and their number is reported. In label and quality subsets a target needs at least 10 positive records. A planned test that cannot be made keeps its place in the Holm family size.
11. **Aggregation weights.** Per ECG and draw: mean weight of the corrupted leads before and after, whether it falls, and the log ratio (reported as geometric mean over ECGs; the ratio of mean weights is also given). When all 12 leads are corrupted the mean weight is 1/12 by construction, so fall and ratio are not reported, only the weight moved between leads. In clean ECGs the weight of each lead is compared by target status.
12. **Recalibration.** A Platt map needs at least 10 positive and 10 negative adaptation records, convergence and a positive slope; otherwise only the intercept is refitted, and with one class the scores stay unchanged. With fewer than 10 positives the source threshold stays. The "prior-shift correction" of section 6 is reported as an adjustment of raw scores for prevalence, because the scores come from a positively weighted loss and are not posterior probabilities.
13. **Explanations.** Rule of section 8 made operational: a method is supported only if the 95% interval of (mean rank correlation between trained seeds) minus (mean rank correlation between trained and random models) lies above zero, with trained seeds, random models and records or patients resampled together. The noise replacement adds real noise to the lead; it does not remove the signal. Leads that share the top score count equally.
14. **Signal quality.** AUROC values are means over single training runs. An analysis within records (named leads against the other leads of the same ECG) is added, because leads of records without an annotation are not proven to be good.
15. **Variance split.** The joint bootstrap SD is reported with the SD of each source alone (others as observed) and the remainder.
16. **Stress battery** is run for the runs that are compared under stress (main arms, gated late-pooling arms, residual network at 100 Hz), not for all configurations.
17. **Decisions after recalibration** are taken on the raw score (all recalibration maps are increasing), so rounding after a map cannot change a class. The log ratio of aggregation weights is defined only if both weights exceed 1e-6; the number of contributing ECGs is reported.
18. **Clarifications of wording, no change of analysis.** Uncertain SB labels: unspecified bradycardia and bradycardia-tachycardia syndrome. The adaptation analysis has three modes besides "no adaptation": prevalence adjustment with source thresholds, target thresholds only, and Platt scaling with target thresholds. PTB-XL: the submitted study had already evaluated models on all folds, so every fold, not only fold 10, counts as previously examined.
19. **Human-validated PTB-XL records.** The data audit (notebook 01) shows that all 2,198 ECGs of fold 10 carry the human-validation flag, so the planned analysis of validated records only is identical to the main analysis. It is reported as this fact and not as a separate result.
20. **F1 in item 10.** F1 is undefined only if a target has neither a positive record nor a positive prediction. If positive records exist and none is predicted, F1 is zero and counts.

Recorded on 2026-12-15, after the first freeze (commit f0007f11d) and before any Georgia result:
21. **Reader of the Georgia headers; freeze written again.** The first run of notebook 05 stopped at the first record. The header, including its diagnosis line, had been read into memory, but no diagnosis code was counted, saved or shown, no signal was saved and no model was applied. The Georgia headers write the signal format as `16x1+24` (one sample per frame), and the format check of the reader accepted only the equivalent form `16+24`. The check now accepts both; nothing else changed. The technical lines of all Georgia headers were then scanned to find any other variant; age, sex and diagnosis lines were discarded unread (notebook 05h, `outputs/r05_headers/georgia_header_formats.csv`). Because this plan and one source file changed, the internal run of notebook 06 is repeated with unchanged code and the freeze file is written again. The internal results were known at this point; they must equal those of the first run, and this is checked.

Recorded on 2026-12-17, after all results, on the editor's comments (no new model run; notebook 07 summarises existing outputs only):
22. **Editor summaries (post hoc, descriptive).** (a) Every paired difference of T1, T2 and T6, clean and under stress, is classified by the rule of section 5.2 (benefit, lower, equivalent, inconclusive); the margin of 0.02 was set for the primary comparison only, so all other classes are descriptive. (b) Seed-matched macro AP differences on clean ECGs of the three cohorts. (c) Gain in validation macro AP after epoch 60 and in the 50 epochs before the selected checkpoint, from the training histories. (d) The Chapman-Shaoxing metadata check of notebook 01 is reported in full.
