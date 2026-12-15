# Data

## `norwegianfire.csv`

Norwegian fire insurance claims, 1972–1992, as distributed in the R package
**ReIns** (data set `norwegianfire`):

> Reynkens, T. and Verbelen, R. (2026). *ReIns: Functions from "Reinsurance:
> Actuarial and Statistical Aspects".* R package version 1.0.16.
> doi:10.32614/CRAN.package.ReIns

| Column | Description |
|---|---|
| `size` | claim size in thousands of Norwegian kroner (kNOK) |
| `year` | year of the claim minus 1900 (72 = 1972, ..., 92 = 1992) |

The file has 9,181 claims, all at least 500 kNOK. The paper uses the threshold
θ = 500 kNOK and keeps the **9,020 claims strictly above it** (161 claims equal
500 kNOK exactly).

To export the same file from R:

```r
library(ReIns)
data(norwegianfire)
write.csv(norwegianfire, "norwegianfire.csv", row.names = FALSE)
```

The data are redistributed here for reproducibility; see the ReIns package for
its license and cite the package when using the data.

## `subsample_n50.csv`

The subsample of n = 50 claims used in Sections 6.2–6.3, created by
`real_data_analysis.draw_subsample`:

```python
x = np.sort(claims[claims > 500])                        # 9,020 claims, increasing order
idx = np.random.default_rng(123).choice(len(x), size=50, replace=False)
subsample = np.sort(x[idx])
```

The file is provided for convenience; `real_data_analysis.py` recreates it from
`norwegianfire.csv` and does not read it.
