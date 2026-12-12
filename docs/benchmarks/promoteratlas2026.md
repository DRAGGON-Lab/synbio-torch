# PromoterAtlas 2026 retrospective audit

Coppens and Ledesma-Amaro, [PromoterAtlas](https://doi.org/10.1038/s41467-026-72837-3),
Nature Communications 17, 6451 (2026). We inspected the [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC13377108/),
Figure 6, Supplementary Information (including S8), the supplementary file description and Supplementary Data 1.
The question here is which expression results a reader can check from deposited evidence alone.

* **Level 1, interface compatibility.** CPU fixture checks cover forward tuple dimensions, dtypes and layout conversion.
  Six released state dictionaries passed structural validation. Upstream forward execution and numerical parity remain untested.
* **Level 2, published artefacts.** We recovered 53 aggregate comparisons and independently rescored the four
  Promoter Calculator baselines on inferred test sets. All neural rows lack individual predictions in these releases.
  Their independent scores remain null. S8 is a scatter plot and supplies no observation IDs.
* **Level 3, independent model**, and **Level 4, full pretraining** were outside this audit. No fitting or inference ran.

## Reproduce locally

Use the repository root, the normal dev environment and original files. These commands retrieve the paper release
and the supplemental table once. The paper ZIP includes the same six checkpoints as the software ZIP.
Skip retrieval if already cached. All three modes work offline. The CLI has no training configuration.

```sh
uv sync --extra dev
uv run python -m examples.promoteratlas2026 UNIT
uv run pytest -q tests/test_promoteratlas2026.py

cache=data/promoteratlas2026
out=runs/promoteratlas2026
mkdir -p "$cache" "$out"
test -f "$cache/paper.zip" || curl -fLsS --retry 2 -o "$cache/paper.zip" \
  https://zenodo.org/api/records/19223939/files/LucasCoppens/PromoterAtlas_paper-Main.zip/content
test -f "$cache/supplement.csv" || curl -fLsS --retry 2 -o "$cache/supplement.csv" \
  https://pmc-oa-opendata.s3.amazonaws.com/PMC13377108.1/41467_2026_72837_MOESM3_ESM.csv
uv run python -m examples.promoteratlas2026 CHECKPOINT_AUDIT \
  --checkpoint "$cache/paper.zip" > "$out/checkpoints.json"
uv run python -m examples.promoteratlas2026 RETROSPECTIVE_BENCHMARK \
  --archive "$cache/paper.zip" --supplement "$cache/supplement.csv" > "$out/results.json"
```

Check exit status and `ok` before using any report. A failed download may require replacing the partial cache file.
`--checkpoint` also accepts the software release ZIP or one local checkpoint under its released filename.
The trusted [manifest](../../examples/promoteratlas2026/manifest.json) fixes versions, SHA-256 digests, sizes,
archive paths, dataset counts, licences and evidence status. Reviewed pins are part of the program.
Do not change them to bypass validation. The audit checks the ZIP, commit and members, or the standalone file,
before restricted `torch.load(weights_only=True, map_location="meta")`. Only the known path or NumPy scalar
metadata types are allowlisted temporarily. Run in a separate process as shown. No upstream code runs.
The CLI reports missing and additional keys, shape, dtype, buffer status, parameter count and metadata errors.
A digest failure prevents inspection and leaves unknown fields null. There is no random model fallback.

## Sources and licences

Verified on 2026-12-12 UTC from SynBio-Torch master `60f75521709cffdc6b29ac3d483cd2f4de7bea93`.
Both Zenodo records are version `Main` dated 2026-03-25. Both ZIP MD5s matched Zenodo.
ZIP comments agreed with GitHub tag commits and the HEADs inspected that day.

| Deposit | GitHub revision | Verified contents |
|---|---|---|
| [Software](https://zenodo.org/records/19223931) | [771d8c0](https://github.com/LucasCoppens/PromoterAtlas/tree/771d8c07bd5b9f97ada1c551371d5c11ef8d8655) | model interfaces, weights, MIT notice |
| [Analysis](https://zenodo.org/records/19223939) | [f54962e](https://github.com/LucasCoppens/PromoterAtlas_paper/tree/f54962e82690a311c271c623c12cd22ffdd6a0a6) | architecture, processing, split and evaluation scripts, expression CSVs, metrics, weights, MIT notice |

Both software licences name Lucas Coppens, 2025. Retain MIT attribution and permission notices for copies.
This implementation uses independent checks. No upstream source, weights, measurements or row predictions are bundled.
The paper and [LaFleur et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9440211/) state
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with third-party exceptions.
The results file attributes the article and reports selected aggregate statistics and our calculations.
Separate redistribution terms for the checkpoint files, the four processed datasets, underlying third-party
measurements, missing Kosuri inputs and the pretraining corpus are unresolved. Keep local copies private.

## Architecture audit

The two archived `dna_transformer.py` files agree on the inspected base contract. B is batch size and L is length.
SynBio-Torch `MaskedLMModel` uses token IDs and an attention mask. `ConvBackbone` embeds IDs and pools.
Neither exposes this exact block stack. No public model family or new dependency was added.

| Component | Archived contract | SynBio-Torch classification |
|---|---|---|
| Input | floating one-hot [B,4,L], 1-wide projection | Small adapter for layout checks. Token embedding replacement would require a new abstraction |
| Hidden | [B,128,L], eight blocks | Small adapter to [B,L,128] |
| Convolutions | two width-three convolutions and GELU inside each residual block | Requires a new abstraction for faithful execution |
| Attention | combined QKV, eight heads, custom rotary Q/K, separate output projection, attention list [B,8,L,L] per block | Requires a new abstraction. Generic HF RoPE already supported, exact equivalence unverified |
| Normalisation and skips | LayerNorm before attention, separate convolution, attention and feedforward skips | Components already supported in PyTorch. Exact composition requires a new abstraction |
| Masking | zeroed positions vs token-based MLM collator | Not required for this audit |
| Output | logits [B,4,L], attention list and optional final latent. Intermediate dictionary also available upstream | Small adapter for tuple. Intermediate dictionary unverified |
| Expression head | frozen base, two width-eight convolutions, max pool, two linear layers, [B,1] at L=86 | Not required for retrospective scoring |
| Checkpoint | nested `model_state_dict`, float32, eight rotary buffers | Small metadata adapter. Training resume incompatible |
| Count | 1,847,428 base parameters, 2,814,469 per expression checkpoint including its base | Already supported by tensor element counts, excluding 64 buffer elements |

## Evidence and discrepancies

The [machine-readable table](promoteratlas2026.results.json) uses shared source hashes, DOI, date and software
versions. Each row keys on architecture, training dataset and test dataset. `paper` comes from
[Supplementary Data 1](https://pmc-oa-opendata.s3.amazonaws.com/PMC13377108.1/41467_2026_72837_MOESM3_ESM.csv),
`archive` from `comprehensive_metrics.csv` and `independent` from pinned row pairs where available.
All 53 Pearson values agree to the supplement's four-decimal reporting precision. The archive summary has more
MSE decimals for the four baselines. The report records those differences. The displayed neural rows below
are same-dataset evaluations. Full cross-evaluations and the simple and Evo2 comparisons are in JSON.

| Model and test set | Test N | Paper r | Archive r | Independent r |
|---|---:|---:|---:|---:|
| PromoterAtlas LaFleur | 540 | 0.9242 | 0.924155990 | unavailable |
| PromoterAtlas Urtecho | 1,091 | 0.9807 | 0.980716118 | unavailable |
| PromoterAtlas Hossain | 435 | 0.8193 | 0.819345959 | unavailable |
| PromoterAtlas Yu | 150 | 0.8980 | 0.898025133 | unavailable |
| PromoterAtlas Kosuri protein | 1,206 | 0.7875 | 0.787478983 | unavailable |
| PromCalc LaFleur | 540 | 0.8494 | 0.849443452 | 0.849443451 |
| PromCalc Urtecho | 1,091 | 0.6877 | 0.687725210 | 0.687725209 |
| PromCalc Hossain | 435 | 0.5621 | 0.562058426 | 0.562058425 |
| PromCalc Yu | 150 | 0.8456 | 0.845645070 | 0.845645070 |

The main text rounds Kosuri to 0.79. The protein script uses log(count + 1), training-set standardisation and
both inverse transforms. Its three input CSVs were absent. No substitute Kosuri data or digitised points were used.
The text's claim about the Urtecho-trained model matching or exceeding PromCalc across datasets needs qualification.
On LaFleur and Yu its supplement values are 0.8373 and 0.8335 versus 0.8494 and 0.8456. No significance test was run.

The transcription inputs are the four processed CSVs derived from LaFleur supplementary workbook 5.
The archived processor exports selected input strings, `promcalc_Tx` and `observed_logTxTxref`.
These files contain neither original observation IDs nor split columns. We retain exact source files and pair
values by dataset and zero-based data-row ordinal. Only the verified file hash gives that ordinal meaning.
`urtecho3c` derives from [Urtecho 2018](https://doi.org/10.1021/acs.biochem.7b01069),
associated with [GSE108535](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE108535).
Its count matches the reporter series, but GEO's categorical factors, names and `RNA_exp_average` do not
establish row or target equivalence. The later genome-wide study on master is distinct. Neither split was reused.

### Split and integrity findings

We replayed `scripts/comprehensive_validation.py` with a single legacy NumPy RandomState(42), one permutation
per file in table order, floor(80%) train, floor(10%) validation, remainder test. The replay file under
`runs/promoteratlas2026/` and per-dataset fingerprints describe inferred assignments only.
Source rows stay intact, including repeats. No malformed values, duplicate complete rows, or exact cross-dataset
overlaps were found. The last two columns count distinct inputs shared by train and test and test rows
included in the archived normalization prefix, respectively.

| Dataset | Paper N | CSV N | Train | Validation | Test | Shared inputs | Test in prefix |
|---|---:|---:|---:|---:|---:|---:|---:|
| LaFleur | 5392 | 5391 | 4312 | 539 | 540 | 16 | 431 |
| Urtecho | 10898 | 10898 | 8718 | 1089 | 1091 | 55 | 869 |
| Hossain | 4350 | 4350 | 3480 | 435 | 435 | 0 | 357 |
| Yu | 1494 | 1493 | 1194 | 149 | 150 | 92 | 116 |

The two one-row discrepancies remain unexplained. Both archived transcription scripts estimate moments from the
first 80% **before permutation**, despite the paper's training-only description. All four checkpoint means and
standard deviations match that prefix. Under replay, 1,773 test rows contribute. Repeated inputs also have
different labels in three files. These are potential leakage routes. The effect on neural performance is unknown.
The evaluator fits no statistics, removes no records and reports overlap both as stored and under the archive's
left-padding equivalence. It cannot establish independence beyond these checks.

### Metric definitions

Pearson r uses the complete aligned vectors. SynBio-Torch `SupervisedTask.epoch_metrics` provides MAE, MSE
and coefficient of determination (1 − SSE/SST). RMSE is the square root of MSE. RMSE and R² are additional
metrics. Constant targets give null R² and either constant vector gives null Pearson. Invalid or unpaired
observations fail. Relative differences divide absolute differences by the absolute reference when nonzero.

We follow the validation script's sign reversal on deposited PromCalc rates and use unchanged measured
log-ratios. These scales differ, so large errors and very negative R² do not measure calibrated agreement.
We use float64 directly instead of round-tripping labels through normalized float32 tensors. This is a plausible
source of the maximum 1.03e-9 correlation gap. No bootstrap intervals or expression strata were re-estimated.
For neural cross-evaluation, the validation script rescales predictions with model statistics and labels with
test-dataset statistics. The training script uses test-dataset statistics for both. The archived aggregates
are preserved as deposited.

## Resources and open questions

Two local CPU runs per mode on arm64 macOS, Python 3.12.16, PyTorch 2.12.0 and NumPy 2.4.6 produced
byte-identical reports on the same UTC date. Wall times including startup were 3.27/3.67 s for UNIT,
3.58/3.89 s for the paper ZIP checkpoint audit and 3.63/3.68 s for scoring. Highest observed RSS was
498,483,200 bytes. The required ZIP and CSV total 236,941,600 bytes. These are local observations only.

The paper reports roughly nine million 200-position inputs from 3,371 species, about 1.8M parameters,
264 epochs and about five days on one NVIDIA A100. The base checkpoint records epoch 238, 60 point masks
and patience 25. Methods and archived training defaults give 20 masks and patience 15. Saved and stopping
epochs can differ. The actual run settings remain unresolved. The [corpus card](https://huggingface.co/datasets/LCoppens/PromoterAtlas-data)
says approximately 2.3 GB while the pinned HDF5 response headers report 29,324,502,808 bytes.
Only metadata was requested. Corpus contents, digest and total storage requirements remain unverified.

The smallest next step is to request stable row IDs, authoritative split files, archived neural prediction pairs,
normalization provenance and rights clarification. Resolve the two count differences and base configuration
before interpreting numerical discrepancies. Independent training would require separate review.
