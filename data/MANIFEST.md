# U.S. nominal Treasury zero curves

VERIFIED on 2026-12-30 against the staged [Federal Reserve Board nominal curve](https://www.federalreserve.gov/data/nominal-yield-curve.htm) research series. The Board publishes a [rolling CSV](https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv). These are fitted yields, subject to revision. Vintage here means the last observation in the staged snapshot. The exact release timestamp could not be confirmed.

| File | Observations | Columns | First date | Last date | SHA-256 |
| --- | ---: | ---: | --- | --- | --- |
| Staged feds200628.csv.gz | 17,093 | 100 | 1961-06-14 | 2026-12-18 | 7bef895bfc687ab9ac9c801cc6548c934a184d08b7abc4a662ec8e9199eaa0e5 |
| [gsw.csv](gsw.csv) | 17,093 | 11 | 1961-06-14 | 2026-12-18 | a7c03b311dd936d73bfc32d760a9c0c5f3edd1c4dda69c036ac6497ba09d89e8 |

To reproduce, decompress the staged file, skip its nine preamble lines, then project the CSV header and every record onto Date and SVENY01 through SVENY10 in that order. Write UTF-8 with LF endings and retain the original field strings. Counts exclude headers. The preamble identifies SVENY as continuously compounded zero yields. Each column is in percent at the indicated whole-year maturity. Discount factors are exp(−years × yield / 100).

The ten-year book uses all 13,806 complete dates beginning 1971-08-16. The other 3,287 rows contain NA and remain in the extract. No missing tenor is filled. The file contains neither swaption quotes nor overnight fixings.
