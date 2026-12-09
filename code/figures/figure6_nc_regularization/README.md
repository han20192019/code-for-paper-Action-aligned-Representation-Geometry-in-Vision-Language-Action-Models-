# Figure 6: NC-Regularization Results

`plot.py` regenerates panels b-d from the processed values in `data/figures/figure6_nc_regularization/source_data.csv`.

From the repository root:

```bash
python run.py figure6
```

The command writes PDF and PNG outputs under `code/figures/figure6_nc_regularization/generated/`. It requires only Matplotlib in addition to the Python standard library.

The CSV records the provenance and interpretation of every dispersion value. Panel c values are sample standard deviations across three seeds (`sample_sd_n3`). For panels b and d, the source tables provide a dispersion value without naming its statistic, so the release intentionally records it as `unspecified_in_source_table` rather than relabeling it.
