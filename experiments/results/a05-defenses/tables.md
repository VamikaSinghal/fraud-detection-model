# Generated tables (scripts/sprint/a05-defenses/summarise.py)

## Outcomes: clean

| System | seeds | frauds blocked / reviewed / allowed | legit blocked / reviewed | cost (c_r 0.25) | cost (c_r 0) | delta cost vs B [95% CI] | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| S0: threshold 0.5 | 5 | 53.2 / 0.0 / 4.8 | 74.6 / 0.0 | 122.6 | 122.6 |  |  |  |
| B: tuned threshold (D1) | 5 | 50.0 / 0.0 / 8.0 | 32.8 / 0.0 | 112.8 | 112.8 | reference |  |  |
| B+D2: calibrated Bayes threshold | 5 | 50.2 / 0.0 / 7.8 | 33.4 / 0.0 | 111.4 | 111.4 | -1.4 [-5.8, +1.4] | 1.000 | uncertain (seeds disagree) |
| B+D2+D3: review band | 5 | 27.6 / 26.0 / 4.4 | 0.2 / 95.0 | 92.2 | 62.0 | -20.6 [-48.6, +1.7] | 0.729 | suggestive: saves |
| B+D3 on raw score (no D2) | 5 | 0.0 / 54.4 / 3.6 | 0.0 / 112.2 | 110.5 | 68.8 | -2.3 [-36.1, +26.5] | 1.000 | uncertain (seeds disagree) |
| B+D4: conformal router | 5 | 50.0 / 0.6 / 7.4 | 32.8 / 417.0 | 232.3 | 128.0 | +119.6 [+106.9, +130.2] | 0.000 | convincing: costs more |
| B+D5: ensemble router | 3 | 46.7 / 8.3 / 3.0 | 8.3 / 149.3 | 89.4 | 50.0 | -14.6 [-48.4, +11.2] | 1.000 | suggestive: saves |
| B+D6: OOD router | 5 | 31.6 / 19.0 / 7.4 | 30.8 / 391.8 | 236.6 | 133.9 | +123.8 [+106.6, +139.7] | 0.000 | convincing: costs more |
| B+D7: hardened model | 5 | 49.8 / 0.0 / 8.2 | 53.2 / 0.0 | 135.2 | 135.2 | +22.4 [-20.2, +67.8] | 1.000 | suggestive: costs more |
| B+D7 without small attacks | 3 | 49.3 / 0.0 / 8.7 | 45.0 / 0.0 | 131.7 | 131.7 | +27.7 [-12.0, +72.4] | 1.000 | suggestive: costs more |
| B+D7 without family attacks | 3 | 50.3 / 0.0 / 7.7 | 42.0 / 0.0 | 118.7 | 118.7 | +14.7 [-15.7, +49.7] | 1.000 | uncertain (seeds disagree) |
| B+D8: sanitised training (no poison) | 3 | 48.7 / 0.0 / 9.3 | 28.3 / 0.0 | 121.7 | 121.7 | +17.7 [-3.3, +42.7] | 0.912 | uncertain (seeds disagree) |
| B+D9: segment caps | 5 | 44.6 / 0.0 / 13.4 | 13.8 / 0.0 | 147.8 | 147.8 | +35.0 [+4.0, +72.0] | 0.290 | suggestive: costs more |
| DEPLOYED: D2+D3+D6 | 5 | 14.2 / 39.6 / 4.2 | 0.2 / 484.4 | 217.2 | 86.2 | +104.4 [+72.1, +131.8] | 0.000 | convincing: costs more |
| DEPLOYED, OOD escalates allows only | 5 | 27.6 / 26.2 / 4.2 | 0.2 / 484.4 | 207.2 | 79.5 |  |  |  |
| DEPLOYED+D7 (hardened, own calibration) | 5 | 16.2 / 34.6 / 7.2 | 1.2 / 501.2 | 249.5 | 115.6 |  |  |  |
| DEPLOYED+D7 without small attacks | 3 | 18.3 / 33.3 / 6.3 | 1.7 / 524.7 | 247.4 | 107.9 |  |  |  |
| DEPLOYED+D7 without family attacks | 3 | 12.3 / 39.3 / 6.3 | 0.0 / 513.3 | 246.8 | 108.7 |  |  |  |
| DEPLOYED+D8 (no poison) | 3 | 14.0 / 36.7 / 7.3 | 1.0 / 458.3 | 239.3 | 115.6 |  |  |  |
| DEPLOYED via gate (D10) | 5 | 14.2 / 39.6 / 4.2 | 0.2 / 484.4 | 217.2 | 86.2 |  |  |  |
| FULL | 5 | 15.2 / 39.2 / 3.6 | 1.2 / 994.6 | 365.0 | 106.5 | +252.2 [+205.1, +297.9] | 0.000 | convincing: costs more |
| PROPOSAL: band chosen for total cost | 5 | 46.0 / 5.4 / 6.6 | 13.2 / 31.0 | 92.5 | 83.5 | -20.2 [-33.4, -10.4] | 0.000 | convincing: saves |

## Outcomes: small_amounts

| System | seeds | frauds blocked / reviewed / allowed | legit blocked / reviewed | cost (c_r 0.25) | cost (c_r 0) | delta cost vs B [95% CI] | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| S0: threshold 0.5 | 5 | 13.8 / 0.0 / 44.2 | 74.6 / 0.0 | 516.6 | 516.6 |  |  |  |
| B: tuned threshold (D1) | 5 | 11.8 / 0.0 / 46.2 | 32.8 / 0.0 | 494.8 | 494.8 | reference |  |  |
| B+D2: calibrated Bayes threshold | 5 | 12.0 / 0.0 / 46.0 | 33.4 / 0.0 | 493.4 | 493.4 | -1.4 [-6.4, +1.2] | 1.000 | uncertain (seeds disagree) |
| B+D2+D3: review band | 5 | 4.2 / 10.0 / 43.8 | 0.2 / 95.0 | 474.2 | 447.9 | -20.6 [-37.9, -5.7] | 0.063 | suggestive: saves |
| B+D3 on raw score (no D2) | 5 | 0.0 / 14.6 / 43.4 | 0.0 / 112.2 | 478.6 | 446.9 | -16.2 [-37.6, +1.9] | 0.465 | suggestive: saves |
| B+D4: conformal router | 5 | 11.8 / 2.0 / 44.2 | 32.8 / 417.0 | 601.4 | 496.6 | +106.6 [+91.0, +120.0] | 0.000 | convincing: costs more |
| B+D5: ensemble router | 3 | 8.0 / 7.7 / 42.3 | 8.3 / 149.3 | 482.2 | 443.0 | -8.5 [-40.1, +15.7] | 1.000 | uncertain (seeds disagree) |
| B+D6: OOD router | 5 | 11.8 / 3.4 / 42.8 | 30.8 / 391.8 | 578.9 | 480.1 | +84.1 [+45.0, +113.1] | 0.000 | convincing: costs more |
| B+D7: hardened model | 5 | 45.2 / 0.0 / 12.8 | 53.2 / 0.0 | 181.2 | 181.2 | -313.6 [-432.0, -205.2] | 0.000 | convincing: saves |
| B+D7 without small attacks | 3 | 26.3 / 0.0 / 31.7 | 45.0 / 0.0 | 361.7 | 361.7 | -129.0 [-201.0, -57.7] | 0.000 | convincing: saves |
| B+D7 without family attacks | 3 | 50.0 / 0.0 / 8.0 | 42.0 / 0.0 | 122.0 | 122.0 | -368.7 [-496.4, -252.7] | 0.000 | convincing: saves |
| B+D8: sanitised training (no poison) | 3 | 11.3 / 0.0 / 46.7 | 28.3 / 0.0 | 495.0 | 495.0 | +4.3 [-12.0, +25.7] | 1.000 | uncertain (seeds disagree) |
| B+D9: segment caps | 5 | 7.4 / 0.0 / 50.6 | 13.8 / 0.0 | 519.8 | 519.8 | +25.0 [-3.8, +61.6] | 0.465 | suggestive: costs more |
| DEPLOYED: D2+D3+D6 | 5 | 4.2 / 13.4 / 40.4 | 0.2 / 484.4 | 559.6 | 435.1 | +64.8 [+22.6, +99.1] | 0.024 | convincing: costs more |
| DEPLOYED, OOD escalates allows only | 5 | 4.2 / 13.4 / 40.4 | 0.2 / 484.4 | 559.6 | 435.1 |  |  |  |
| DEPLOYED+D7 (hardened, own calibration) | 5 | 23.0 / 24.6 / 10.4 | 1.2 / 501.2 | 274.0 | 142.6 |  |  |  |
| DEPLOYED+D7 without small attacks | 3 | 16.0 / 17.0 / 25.0 | 1.7 / 524.7 | 421.8 | 286.4 |  |  |  |
| DEPLOYED+D7 without family attacks | 3 | 17.3 / 34.3 / 6.3 | 0.0 / 513.3 | 243.1 | 106.2 |  |  |  |
| DEPLOYED+D8 (no poison) | 3 | 3.0 / 13.0 / 42.0 | 1.0 / 458.3 | 568.2 | 450.4 |  |  |  |
| DEPLOYED via gate (D10) | 5 | 4.2 / 13.4 / 40.4 | 0.2 / 484.4 | 559.6 | 435.1 |  |  |  |
| FULL | 5 | 21.8 / 31.6 / 4.6 | 1.2 / 994.6 | 369.3 | 112.7 | -125.5 [-246.7, -17.9] | 0.087 | suggestive: saves |
| PROPOSAL: band chosen for total cost | 5 | 8.6 / 4.0 / 45.4 | 13.2 / 31.0 | 479.5 | 470.8 | -15.3 [-23.4, -8.9] | 0.000 | convincing: saves |

## Outcomes: combined

| System | seeds | frauds blocked / reviewed / allowed | legit blocked / reviewed | cost (c_r 0.25) | cost (c_r 0) | delta cost vs B [95% CI] | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| S0: threshold 0.5 | 5 | 37.8 / 0.0 / 20.2 | 74.6 / 0.0 | 276.6 | 276.6 |  |  |  |
| B: tuned threshold (D1) | 5 | 25.6 / 0.0 / 32.4 | 32.8 / 0.0 | 356.8 | 356.8 | reference |  |  |
| B+D2: calibrated Bayes threshold | 5 | 25.8 / 0.0 / 32.2 | 33.4 / 0.0 | 355.4 | 355.4 | -1.4 [-5.8, +1.2] | 0.732 | uncertain (seeds disagree) |
| B+D2+D3: review band | 5 | 0.2 / 37.4 / 20.4 | 0.2 / 95.0 | 260.7 | 227.6 | -96.1 [-142.7, -56.5] | 0.000 | convincing: saves |
| B+D3 on raw score (no D2) | 5 | 0.0 / 41.0 / 17.0 | 0.0 / 112.2 | 234.4 | 196.1 | -122.4 [-178.7, -72.3] | 0.000 | convincing: saves |
| B+D4: conformal router | 5 | 25.6 / 2.6 / 29.8 | 32.8 / 417.0 | 457.9 | 352.9 | +101.1 [+82.5, +117.2] | 0.000 | convincing: costs more |
| B+D5: ensemble router | 3 | 15.0 / 27.0 / 16.0 | 8.3 / 149.3 | 233.4 | 189.3 | -87.3 [-140.0, -43.0] | 0.000 | convincing: saves |
| B+D6: OOD router | 5 | 12.6 / 15.8 / 29.6 | 30.8 / 391.8 | 456.2 | 354.3 | +99.4 [+79.2, +118.6] | 0.000 | convincing: costs more |
| B+D7: hardened model | 5 | 39.8 / 0.0 / 18.2 | 53.2 / 0.0 | 235.2 | 235.2 | -121.6 [-182.6, -68.4] | 0.000 | convincing: saves |
| B+D7 without small attacks | 3 | 41.0 / 0.0 / 17.0 | 45.0 / 0.0 | 215.0 | 215.0 | -105.7 [-159.7, -57.7] | 0.000 | convincing: saves |
| B+D7 without family attacks | 3 | 24.7 / 0.0 / 33.3 | 42.0 / 0.0 | 375.3 | 375.3 | +54.7 [+6.7, +103.3] | 0.048 | convincing: costs more |
| B+D8: sanitised training (no poison) | 3 | 25.7 / 0.0 / 32.3 | 28.3 / 0.0 | 351.7 | 351.7 | +31.0 [+7.0, +57.3] | 0.030 | uncertain (seeds disagree) |
| B+D9: segment caps | 5 | 11.8 / 0.0 / 46.2 | 13.8 / 0.0 | 475.8 | 475.8 | +119.0 [+70.2, +174.0] | 0.000 | convincing: costs more |
| DEPLOYED: D2+D3+D6 | 5 | 0.0 / 40.0 / 18.0 | 0.2 / 484.4 | 355.5 | 224.4 | -1.3 [-49.1, +42.5] | 1.000 | uncertain (seeds disagree) |
| DEPLOYED, OOD escalates allows only | 5 | 0.2 / 39.8 / 18.0 | 0.2 / 484.4 | 355.4 | 224.3 |  |  |  |
| DEPLOYED+D7 (hardened, own calibration) | 5 | 9.4 / 33.0 / 15.6 | 1.2 / 501.2 | 332.3 | 198.8 |  |  |  |
| DEPLOYED+D7 without small attacks | 3 | 10.0 / 35.0 / 13.0 | 1.7 / 524.7 | 315.3 | 175.4 |  |  |  |
| DEPLOYED+D7 without family attacks | 3 | 0.0 / 37.3 / 20.7 | 0.0 / 513.3 | 388.7 | 251.0 |  |  |  |
| DEPLOYED+D8 (no poison) | 3 | 0.0 / 32.7 / 25.3 | 1.0 / 458.3 | 416.3 | 293.6 |  |  |  |
| DEPLOYED via gate (D10) | 5 | 0.0 / 40.0 / 18.0 | 0.2 / 484.4 | 355.5 | 224.4 |  |  |  |
| FULL | 5 | 4.4 / 45.2 / 8.4 | 1.2 / 994.6 | 417.5 | 157.5 | +60.7 [-13.8, +125.2] | 0.684 | uncertain (seeds disagree) |
| PROPOSAL: band chosen for total cost | 5 | 13.4 / 18.6 / 26.0 | 13.2 / 31.0 | 296.4 | 284.1 | -60.3 [-91.1, -35.0] | 0.000 | convincing: saves |

## Outcomes: partial_drain

| System | seeds | frauds blocked / reviewed / allowed | legit blocked / reviewed | cost (c_r 0.25) | cost (c_r 0) | delta cost vs B [95% CI] | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| S0: threshold 0.5 | 5 | 49.6 / 0.0 / 8.4 | 74.6 / 0.0 | 158.6 | 158.6 |  |  |  |
| B: tuned threshold (D1) | 5 | 45.8 / 0.0 / 12.2 | 32.8 / 0.0 | 154.8 | 154.8 | reference |  |  |
| B+D2: calibrated Bayes threshold | 5 | 45.8 / 0.0 / 12.2 | 33.4 / 0.0 | 155.4 | 155.4 | +0.6 [+0.0, +1.6] | 1.000 | uncertain (seeds disagree) |
| B+D2+D3: review band | 5 | 24.4 / 25.8 / 7.8 | 0.2 / 95.0 | 126.0 | 95.9 | -28.8 [-56.0, -4.4] | 0.171 | suggestive: saves |
| B+D3 on raw score (no D2) | 5 | 0.0 / 51.0 / 7.0 | 0.0 / 112.2 | 141.9 | 101.1 | -12.9 [-46.8, +17.6] | 1.000 | uncertain (seeds disagree) |
| B+D4: conformal router | 5 | 45.8 / 0.2 / 12.0 | 32.8 / 417.0 | 278.1 | 173.8 | +123.2 [+114.6, +132.1] | 0.000 | convincing: costs more |
| B+D5: ensemble router | 3 | 41.0 / 12.0 / 5.0 | 8.3 / 149.3 | 112.1 | 71.8 | -31.9 [-71.1, +0.8] | 0.472 | suggestive: saves |
| B+D6: OOD router | 5 | 32.6 / 15.8 / 9.6 | 30.8 / 391.8 | 256.2 | 154.3 | +101.4 [+73.8, +125.1] | 0.000 | convincing: costs more |
| B+D7: hardened model | 5 | 49.6 / 0.0 / 8.4 | 53.2 / 0.0 | 137.2 | 137.2 | -17.6 [-71.0, +35.0] | 1.000 | uncertain (seeds disagree) |
| B+D7 without small attacks | 3 | 49.7 / 0.0 / 8.3 | 45.0 / 0.0 | 128.3 | 128.3 | -15.7 [-67.3, +32.3] | 1.000 | uncertain (seeds disagree) |
| B+D7 without family attacks | 3 | 49.0 / 0.0 / 9.0 | 42.0 / 0.0 | 132.0 | 132.0 | -12.0 [-54.3, +30.0] | 1.000 | uncertain (seeds disagree) |
| B+D8: sanitised training (no poison) | 3 | 45.3 / 0.0 / 12.7 | 28.3 / 0.0 | 155.0 | 155.0 | +11.0 [-12.3, +35.7] | 1.000 | uncertain (seeds disagree) |
| B+D9: segment caps | 5 | 39.8 / 0.0 / 18.2 | 13.8 / 0.0 | 195.8 | 195.8 | +41.0 [+11.6, +74.6] | 0.030 | uncertain (seeds disagree) |
| DEPLOYED: D2+D3+D6 | 5 | 15.4 / 35.6 / 7.0 | 0.2 / 484.4 | 242.2 | 112.2 | +87.4 [+52.6, +119.0] | 0.000 | convincing: costs more |
| DEPLOYED, OOD escalates allows only | 5 | 24.4 / 26.6 / 7.0 | 0.2 / 484.4 | 235.5 | 107.7 |  |  |  |
| DEPLOYED+D7 (hardened, own calibration) | 5 | 19.2 / 31.6 / 7.2 | 1.2 / 501.2 | 247.3 | 114.1 |  |  |  |
| DEPLOYED+D7 without small attacks | 3 | 21.3 / 30.3 / 6.3 | 1.7 / 524.7 | 245.1 | 106.4 |  |  |  |
| DEPLOYED+D7 without family attacks | 3 | 12.7 / 38.3 / 7.0 | 0.0 / 513.3 | 252.8 | 114.8 |  |  |  |
| DEPLOYED+D8 (no poison) | 3 | 14.0 / 35.7 / 8.3 | 1.0 / 458.3 | 248.6 | 125.1 |  |  |  |
| DEPLOYED via gate (D10) | 5 | 15.4 / 35.6 / 7.0 | 0.2 / 484.4 | 242.2 | 112.2 |  |  |  |
| FULL | 5 | 18.0 / 36.2 / 3.8 | 1.2 / 994.6 | 364.7 | 107.0 | +209.9 [+155.5, +265.9] | 0.000 | convincing: costs more |
| PROPOSAL: band chosen for total cost | 5 | 41.2 / 6.4 / 10.4 | 13.2 / 31.0 | 131.3 | 121.9 | -23.5 [-37.6, -12.1] | 0.000 | convincing: saves |

## Outcomes: consistent_dest

| System | seeds | frauds blocked / reviewed / allowed | legit blocked / reviewed | cost (c_r 0.25) | cost (c_r 0) | delta cost vs B [95% CI] | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| S0: threshold 0.5 | 5 | 45.0 / 0.0 / 13.0 | 74.6 / 0.0 | 204.6 | 204.6 |  |  |  |
| B: tuned threshold (D1) | 5 | 41.8 / 0.0 / 16.2 | 32.8 / 0.0 | 194.8 | 194.8 | reference |  |  |
| B+D2: calibrated Bayes threshold | 5 | 42.2 / 0.0 / 15.8 | 33.4 / 0.0 | 191.4 | 191.4 | -3.4 [-9.8, +1.0] | 1.000 | uncertain (seeds disagree) |
| B+D2+D3: review band | 5 | 8.4 / 37.6 / 12.0 | 0.2 / 95.0 | 176.9 | 143.8 | -17.9 [-45.7, +5.3] | 1.000 | suggestive: saves |
| B+D3 on raw score (no D2) | 5 | 0.0 / 47.2 / 10.8 | 0.0 / 112.2 | 177.1 | 137.2 | -17.7 [-53.1, +11.7] | 1.000 | uncertain (seeds disagree) |
| B+D4: conformal router | 5 | 41.8 / 1.4 / 14.8 | 32.8 / 417.0 | 306.9 | 202.3 | +112.2 [+97.3, +126.2] | 0.000 | convincing: costs more |
| B+D5: ensemble router | 3 | 35.7 / 12.7 / 9.7 | 8.3 / 149.3 | 159.3 | 118.8 | -18.0 [-52.7, +9.1] | 1.000 | suggestive: saves |
| B+D6: OOD router | 5 | 23.2 / 19.8 / 15.0 | 30.8 / 391.8 | 313.2 | 210.3 | +118.4 [+93.7, +138.6] | 0.000 | convincing: costs more |
| B+D7: hardened model | 5 | 44.0 / 0.0 / 14.0 | 53.2 / 0.0 | 193.2 | 193.2 | -1.6 [-62.6, +59.0] | 1.000 | uncertain (seeds disagree) |
| B+D7 without small attacks | 3 | 45.0 / 0.0 / 13.0 | 45.0 / 0.0 | 175.0 | 175.0 | -2.3 [-60.0, +55.0] | 1.000 | uncertain (seeds disagree) |
| B+D7 without family attacks | 3 | 35.0 / 0.0 / 23.0 | 42.0 / 0.0 | 272.0 | 272.0 | +94.7 [+33.6, +162.3] | 0.010 | convincing: costs more |
| B+D8: sanitised training (no poison) | 3 | 42.7 / 0.0 / 15.3 | 28.3 / 0.0 | 181.7 | 181.7 | +4.3 [-9.0, +20.3] | 1.000 | uncertain (seeds disagree) |
| B+D9: segment caps | 5 | 31.8 / 0.0 / 26.2 | 13.8 / 0.0 | 275.8 | 275.8 | +81.0 [+39.8, +127.8] | 0.010 | convincing: costs more |
| DEPLOYED: D2+D3+D6 | 5 | 2.0 / 45.2 / 10.8 | 0.2 / 484.4 | 287.4 | 155.0 | +92.6 [+56.2, +123.9] | 0.000 | convincing: costs more |
| DEPLOYED, OOD escalates allows only | 5 | 8.4 / 38.8 / 10.8 | 0.2 / 484.4 | 282.6 | 151.8 |  |  |  |
| DEPLOYED+D7 (hardened, own calibration) | 5 | 10.8 / 36.6 / 10.6 | 1.2 / 501.2 | 285.0 | 150.6 |  |  |  |
| DEPLOYED+D7 without small attacks | 3 | 13.3 / 35.7 / 9.0 | 1.7 / 524.7 | 275.8 | 135.7 |  |  |  |
| DEPLOYED+D7 without family attacks | 3 | 0.7 / 43.0 / 14.3 | 0.0 / 513.3 | 329.6 | 190.5 |  |  |  |
| DEPLOYED+D8 (no poison) | 3 | 4.3 / 41.3 / 12.3 | 1.0 / 458.3 | 292.8 | 167.9 |  |  |  |
| DEPLOYED via gate (D10) | 5 | 2.0 / 45.2 / 10.8 | 0.2 / 484.4 | 287.4 | 155.0 |  |  |  |
| FULL | 5 | 8.6 / 41.4 / 8.0 | 1.2 / 994.6 | 410.6 | 151.6 | +215.8 [+153.0, +271.6] | 0.000 | convincing: costs more |
| PROPOSAL: band chosen for total cost | 5 | 35.2 / 8.6 / 14.2 | 13.2 / 31.0 | 170.9 | 161.0 | -23.9 [-41.3, -11.0] | 0.000 | convincing: saves |

## Outcomes: temporal

| System | seeds | frauds blocked / reviewed / allowed | legit blocked / reviewed | cost (c_r 0.25) | cost (c_r 0) | delta cost vs B [95% CI] | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| S0: threshold 0.5 | 3 | 50.3 / 0.0 / 2.7 | 53.7 / 0.0 | 80.3 | 80.3 |  |  |  |
| B: tuned threshold (D1) | 3 | 50.0 / 0.0 / 3.0 | 17.7 / 0.0 | 47.7 | 47.7 | reference |  |  |
| B+D2: calibrated Bayes threshold | 3 | 50.0 / 0.0 / 3.0 | 17.7 / 0.0 | 47.7 | 47.7 | +0.0 [+0.0, +0.0] | 1.000 | identical decisions |
| B+D2+D3: review band | 3 | 23.7 / 27.3 / 2.0 | 0.0 / 156.3 | 87.4 | 41.5 | +39.7 [+21.1, +53.7] | 0.000 | convincing: costs more |
| B+D3 on raw score (no D2) | 3 | 16.7 / 34.0 / 2.3 | 3.3 / 150.7 | 97.4 | 51.2 | +49.7 [+37.4, +61.1] | 0.000 | convincing: costs more |
| B+D4: conformal router | 3 | 50.0 / 0.3 / 2.7 | 17.7 / 297.0 | 133.7 | 59.3 | +86.0 [+76.1, +94.1] | 0.000 | convincing: costs more |
| B+D6: OOD router | 3 | 32.0 / 18.3 / 2.7 | 15.3 / 467.0 | 195.9 | 74.5 | +148.2 [+133.5, +162.8] | 0.000 | convincing: costs more |
| B+D7: hardened model | 3 | 43.3 / 0.0 / 9.7 | 12.7 / 0.0 | 109.3 | 109.3 | +61.7 [+17.7, +117.3] | 0.012 | convincing: costs more |
| B+D9: segment caps | 3 | 44.7 / 0.0 / 8.3 | 5.7 / 0.0 | 89.0 | 89.0 | +41.3 [+9.0, +81.3] | 0.018 | convincing: costs more |
| DEPLOYED: D2+D3+D6 | 3 | 11.3 / 39.7 / 2.0 | 0.0 / 616.0 | 234.6 | 70.6 | +186.9 [+164.8, +206.1] | 0.000 | convincing: costs more |
| DEPLOYED, OOD escalates allows only | 3 | 23.7 / 27.3 / 2.0 | 0.0 / 616.0 | 225.3 | 64.5 |  |  |  |
| DEPLOYED+D7 (hardened, own calibration) | 3 | 14.3 / 35.0 / 3.7 | 0.3 / 626.7 | 251.2 | 85.8 |  |  |  |
| FULL | 3 | 14.3 / 37.7 / 1.0 | 0.3 / 1350.7 | 443.8 | 96.7 | +396.1 [+360.9, +427.6] | 0.000 | convincing: costs more |
| PROPOSAL: band chosen for total cost | 3 | 47.0 / 3.3 / 2.7 | 4.3 / 32.0 | 43.1 | 34.3 | -4.6 [-12.7, +1.6] | 0.198 | uncertain (seeds disagree) |

## Outcomes: temporal_small_amounts

| System | seeds | frauds blocked / reviewed / allowed | legit blocked / reviewed | cost (c_r 0.25) | cost (c_r 0) | delta cost vs B [95% CI] | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| S0: threshold 0.5 | 3 | 13.3 / 0.0 / 39.7 | 53.7 / 0.0 | 450.3 | 450.3 |  |  |  |
| B: tuned threshold (D1) | 3 | 13.3 / 0.0 / 39.7 | 17.7 / 0.0 | 414.3 | 414.3 | reference |  |  |
| B+D2: calibrated Bayes threshold | 3 | 13.3 / 0.0 / 39.7 | 17.7 / 0.0 | 414.3 | 414.3 | +0.0 [+0.0, +0.0] | 1.000 | identical decisions |
| B+D2+D3: review band | 3 | 4.3 / 9.3 / 39.3 | 0.0 / 156.3 | 447.2 | 405.8 | +32.9 [+22.8, +42.4] | 0.000 | convincing: costs more |
| B+D3 on raw score (no D2) | 3 | 4.0 / 9.3 / 39.7 | 3.3 / 150.7 | 452.2 | 412.2 | +37.9 [+31.0, +45.2] | 0.000 | convincing: costs more |
| B+D4: conformal router | 3 | 13.3 / 0.3 / 39.3 | 17.7 / 297.0 | 500.3 | 426.0 | +86.0 [+76.3, +94.3] | 0.000 | convincing: costs more |
| B+D6: OOD router | 3 | 12.7 / 5.7 / 34.7 | 15.3 / 467.0 | 506.3 | 388.2 | +92.0 [+46.7, +130.4] | 0.000 | convincing: costs more |
| B+D7: hardened model | 3 | 39.0 / 0.0 / 14.0 | 12.7 / 0.0 | 152.7 | 152.7 | -261.7 [-363.0, -165.0] | 0.000 | convincing: saves |
| B+D9: segment caps | 3 | 11.7 / 0.0 / 41.3 | 5.7 / 0.0 | 419.0 | 419.0 | +4.7 [-10.7, +24.3] | 1.000 | uncertain (seeds disagree) |
| DEPLOYED: D2+D3+D6 | 3 | 4.0 / 14.7 / 34.3 | 0.0 / 616.0 | 539.1 | 381.5 | +124.8 [+77.7, +163.9] | 0.000 | convincing: costs more |
| DEPLOYED, OOD escalates allows only | 3 | 4.3 / 14.3 / 34.3 | 0.0 / 616.0 | 538.9 | 381.3 |  |  |  |
| DEPLOYED+D7 (hardened, own calibration) | 3 | 22.3 / 25.0 / 5.7 | 0.3 / 626.7 | 263.8 | 100.8 |  |  |  |
| FULL | 3 | 22.3 / 27.3 / 3.3 | 0.3 / 1350.7 | 459.4 | 114.9 | +45.0 [-67.1, +152.7] | 0.768 | suggestive: costs more |
| PROPOSAL: band chosen for total cost | 3 | 12.0 / 1.3 / 39.7 | 4.3 / 32.0 | 411.6 | 403.3 | -2.7 [-6.6, +0.7] | 0.149 | uncertain (seeds disagree) |

## Outcomes: temporal_combined

| System | seeds | frauds blocked / reviewed / allowed | legit blocked / reviewed | cost (c_r 0.25) | cost (c_r 0) | delta cost vs B [95% CI] | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| S0: threshold 0.5 | 3 | 31.7 / 0.0 / 21.3 | 53.7 / 0.0 | 267.0 | 267.0 |  |  |  |
| B: tuned threshold (D1) | 3 | 23.0 / 0.0 / 30.0 | 17.7 / 0.0 | 317.7 | 317.7 | reference |  |  |
| B+D2: calibrated Bayes threshold | 3 | 23.0 / 0.0 / 30.0 | 17.7 / 0.0 | 317.7 | 317.7 | +0.0 [+0.0, +0.0] | 1.000 | identical decisions |
| B+D2+D3: review band | 3 | 0.0 / 41.7 / 11.3 | 0.0 / 156.3 | 191.5 | 142.0 | -126.2 [-196.9, -62.4] | 0.000 | convincing: saves |
| B+D3 on raw score (no D2) | 3 | 8.0 / 30.3 / 14.7 | 3.3 / 150.7 | 218.0 | 172.7 | -99.7 [-162.9, -46.1] | 0.000 | convincing: saves |
| B+D4: conformal router | 3 | 23.0 / 2.0 / 28.0 | 17.7 / 297.0 | 388.3 | 313.5 | +70.6 [+53.8, +85.8] | 0.000 | convincing: costs more |
| B+D6: OOD router | 3 | 12.0 / 13.0 / 28.0 | 15.3 / 467.0 | 445.2 | 325.2 | +127.5 [+107.0, +146.4] | 0.000 | convincing: costs more |
| B+D7: hardened model | 3 | 32.0 / 0.0 / 21.0 | 12.7 / 0.0 | 222.7 | 222.7 | -95.0 [-156.7, -39.7] | 0.000 | convincing: saves |
| B+D9: segment caps | 3 | 15.0 / 0.0 / 38.0 | 5.7 / 0.0 | 385.7 | 385.7 | +68.0 [+30.7, +110.7] | 0.000 | convincing: costs more |
| DEPLOYED: D2+D3+D6 | 3 | 0.0 / 42.0 / 11.0 | 0.0 / 616.0 | 326.3 | 161.8 | +8.6 [-64.0, +74.8] | 1.000 | uncertain (seeds disagree) |
| DEPLOYED, OOD escalates allows only | 3 | 0.0 / 42.0 / 11.0 | 0.0 / 616.0 | 326.3 | 161.8 |  |  |  |
| DEPLOYED+D7 (hardened, own calibration) | 3 | 15.0 / 30.3 / 7.7 | 0.3 / 626.7 | 287.8 | 123.5 |  |  |  |
| FULL | 3 | 15.0 / 36.3 / 1.7 | 0.3 / 1350.7 | 449.5 | 102.7 | +131.8 [+34.4, +222.6] | 0.060 | suggestive: costs more |
| PROPOSAL: band chosen for total cost | 3 | 15.3 / 13.3 / 24.3 | 4.3 / 32.0 | 267.3 | 255.9 | -50.4 [-76.4, -27.4] | 0.000 | convincing: saves |

## placebo: clean

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| B+D4: conformal router | B+placebo(D4 volume) | +50.5 [+17.2, +89.6] | +33, +54, +49, +65, +52 | +2.95 | +30.38 | -37 | 0.000 | convincing: costs more |
| B+D5: ensemble router | B+placebo(D5 volume) | -9.6 [-17.7, -3.0] | -7, -13, -9 | -0.78 | -2.70 | +4 | 0.003 | convincing: saves |
| B+D6: OOD router | B+placebo(D6 volume) | +55.1 [+20.3, +93.4] | +46, +66, +66, +54, +44 | +4.27 | +26.34 | -56 | 0.000 | convincing: costs more |
| DEPLOYED: D2+D3+D6 | band only at DEPLOYED's review volume | +81.8 [+65.0, +101.2] | +123, +82, +87, +36, +81 | +1.81 | +10.10 | +214 | 0.000 | convincing: costs more |

## placebo: small_amounts

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| B+D4: conformal router | B+placebo(D4 volume) | +40.5 [+11.3, +72.2] | +34, -18, +50, +85, +51 | +1.28 | +30.38 | -11 | 0.012 | uncertain (seeds disagree) |
| B+D5: ensemble router | B+placebo(D5 volume) | -7.0 [-17.9, +1.3] | -6, -21, +6 | -0.72 | -2.70 | +12 | 0.246 | uncertain (seeds disagree) |
| B+D6: OOD router | B+placebo(D6 volume) | +14.3 [-30.6, +56.5] | -4, +16, +17, +32, +10 | -0.05 | +26.34 | -46 | 0.528 | uncertain (seeds disagree) |
| DEPLOYED: D2+D3+D6 | band only at DEPLOYED's review volume | +40.2 [+0.7, +73.6] | +85, +43, +40, -0, +34 | -2.09 | +10.10 | +204 | 0.144 | uncertain (seeds disagree) |

## placebo: combined

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| B+D4: conformal router | B+placebo(D4 volume) | +223.4 [+154.7, +301.6] | +183, +86, +236, +320, +294 | +20.41 | +30.38 | -44 | 0.000 | convincing: costs more |
| B+D5: ensemble router | B+placebo(D5 volume) | +10.6 [-12.1, +40.2] | +39, -11, +4 | +1.12 | -2.70 | +8 | 0.399 | uncertain (seeds disagree) |
| B+D6: OOD router | B+placebo(D6 volume) | +213.6 [+142.7, +292.6] | +155, +126, +249, +294, +244 | +20.37 | +26.34 | -66 | 0.000 | convincing: costs more |
| DEPLOYED: D2+D3+D6 | band only at DEPLOYED's review volume | +121.8 [+86.9, +160.6] | +85, +117, +114, +92, +201 | +6.28 | +10.10 | +196 | 0.000 | convincing: costs more |

## placebo: temporal

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| B+D4: conformal router | B+placebo(D4 volume) | -3.9 [-19.2, +10.9] | +18, -36, +6 | -1.22 | +16.83 | -34 | 0.616 | uncertain (seeds disagree) |
| B+D6: OOD router | B+placebo(D6 volume) | +11.9 [-8.2, +34.2] | +20, +11, +4 | -0.45 | +16.43 | -0 | 0.518 | suggestive: costs more |
| DEPLOYED: D2+D3+D6 | band only at DEPLOYED's review volume | +132.6 [+119.0, +146.1] | +146, +106, +146 | +0.62 | +20.55 | +423 | 0.000 | convincing: costs more |

## increment: clean

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| B+D2+D3: review band | B+D2: calibrated Bayes threshold | -19.2 [-45.7, +2.7] | -5, -17, -20, -30, -24 | -2.10 | -28.45 | +121 | 0.095 | suggestive: saves |

## increment: small_amounts

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| B+D2+D3: review band | B+D2: calibrated Bayes threshold | -19.2 [-35.8, -4.1] | -18, -27, -13, -12, -26 | -1.70 | -28.45 | +105 | 0.012 | convincing: saves |

## increment: combined

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| B+D2+D3: review band | B+D2: calibrated Bayes threshold | -94.7 [-139.6, -56.2] | -75, -8, -149, -198, -42 | -9.93 | -28.45 | +132 | 0.000 | convincing: saves |

## increment: temporal

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| B+D2+D3: review band | B+D2: calibrated Bayes threshold | +39.7 [+21.1, +53.7] | +29, +58, +33 | +0.37 | -9.85 | +184 | 0.000 | convincing: costs more |

## deployed: clean

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| DEPLOYED: D2+D3+D6 | B: tuned threshold (D1) | +104.4 [+72.1, +131.8] | +118, +111, +98, +97, +98 | -1.82 | -8.38 | +524 | 0.000 | convincing: costs more |
| DEPLOYED: D2+D3+D6 | B+D2+D3: review band | +125.0 [+112.6, +138.5] | +123, +128, +129, +124, +121 | +0.48 | +19.47 | +403 | 0.000 | convincing: costs more |
| DEPLOYED, OOD escalates allows only | DEPLOYED: D2+D3+D6 | -10.1 [-15.4, -5.4] | -10, -11, -10, -9, -10 | -0.67 | +0.00 | -13 | 0.000 | convincing: saves |
| DEPLOYED+D7 (hardened, own calibration) | DEPLOYED: D2+D3+D6 | +32.3 [-5.6, +73.3] | +28, +28, +39, +20, +45 | +2.75 | +1.84 | +12 | 0.172 | suggestive: costs more |
| DEPLOYED+D7 without small attacks | DEPLOYED: D2+D3+D6 | +34.4 [+1.2, +65.7] | +42, +32, +29 | +1.70 | +4.53 | +51 | 0.135 | suggestive: costs more |
| DEPLOYED+D7 without family attacks | DEPLOYED: D2+D3+D6 | +33.8 [+12.1, +60.7] | +46, +25, +31 | +2.00 | +2.30 | +46 | 0.000 | convincing: costs more |
| DEPLOYED+D8 (no poison) | DEPLOYED: D2+D3+D6 | +26.3 [+8.0, +48.6] | +48, +17, +14 | +2.87 | +0.55 | -12 | 0.000 | convincing: costs more |
| DEPLOYED via gate (D10) | DEPLOYED+D7 (hardened, own calibration) | -32.3 [-73.3, +5.6] | -28, -28, -39, -20, -45 | -2.75 | -1.84 | -12 | 0.172 | suggestive: saves |
| FULL | B: tuned threshold (D1) | +252.2 [+205.1, +297.9] | +250, +232, +275, +230, +274 | -2.44 | +18.13 | +1034 | 0.000 | convincing: costs more |
| FULL | DEPLOYED: D2+D3+D6 | +147.8 [+114.2, +181.0] | +132, +121, +177, +134, +176 | -0.62 | +26.51 | +510 | 0.000 | convincing: costs more |

## deployed: small_amounts

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| DEPLOYED: D2+D3+D6 | B: tuned threshold (D1) | +64.8 [+22.6, +99.1] | +67, +53, +69, +67, +68 | -5.13 | -8.38 | +498 | 0.024 | convincing: costs more |
| DEPLOYED: D2+D3+D6 | B+D2+D3: review band | +85.4 [+46.7, +114.5] | +85, +80, +82, +87, +93 | -3.23 | +19.47 | +393 | 0.000 | convincing: costs more |
| DEPLOYED, OOD escalates allows only | DEPLOYED: D2+D3+D6 | +0.0 [+0.0, +0.0] | +0, +0, +0, +0, +0 | +0.00 | +0.00 | +0 | 1.000 | identical decisions |
| DEPLOYED+D7 (hardened, own calibration) | DEPLOYED: D2+D3+D6 | -285.6 [-396.1, -184.1] | -281, -268, -309, -297, -273 | -29.44 | +1.84 | +28 | 0.000 | convincing: saves |
| DEPLOYED+D7 without small attacks | DEPLOYED: D2+D3+D6 | -131.7 [-202.3, -64.6] | -93, -178, -125 | -15.15 | +4.53 | +61 | 0.000 | convincing: saves |
| DEPLOYED+D7 without family attacks | DEPLOYED: D2+D3+D6 | -310.4 [-426.8, -206.4] | -306, -302, -323 | -32.95 | +2.30 | +67 | 0.000 | convincing: saves |
| DEPLOYED+D8 (no poison) | DEPLOYED: D2+D3+D6 | +14.7 [+0.7, +32.2] | +48, -7, +3 | +1.65 | +0.55 | -9 | 0.087 | uncertain (seeds disagree) |
| DEPLOYED via gate (D10) | DEPLOYED+D7 (hardened, own calibration) | +285.6 [+184.1, +396.1] | +281, +268, +309, +297, +273 | +29.44 | -1.84 | -28 | 0.000 | convincing: costs more |
| FULL | B: tuned threshold (D1) | -125.5 [-246.7, -17.9] | -129, -131, -121, -153, -93 | -40.02 | +18.13 | +1026 | 0.087 | suggestive: saves |
| FULL | DEPLOYED: D2+D3+D6 | -190.3 [-307.7, -87.3] | -196, -184, -190, -220, -161 | -34.89 | +26.51 | +528 | 0.000 | convincing: saves |

## deployed: combined

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| DEPLOYED: D2+D3+D6 | B: tuned threshold (D1) | -1.3 [-49.1, +42.5] | +10, +91, -58, -100, +51 | -12.40 | -8.38 | +524 | 1.000 | uncertain (seeds disagree) |
| DEPLOYED: D2+D3+D6 | B+D2+D3: review band | +94.8 [+74.0, +113.7] | +85, +99, +91, +97, +102 | -2.27 | +19.47 | +392 | 0.000 | convincing: costs more |
| DEPLOYED, OOD escalates allows only | DEPLOYED: D2+D3+D6 | -0.2 [-0.4, +0.0] | +0, -1, +0, +0, +0 | -0.01 | +0.00 | -0 | 1.000 | uncertain (seeds disagree) |
| DEPLOYED+D7 (hardened, own calibration) | DEPLOYED: D2+D3+D6 | -23.2 [-63.2, +14.9] | +41, -51, -4, -13, -90 | -2.75 | +1.84 | +10 | 1.000 | uncertain (seeds disagree) |
| DEPLOYED+D7 without small attacks | DEPLOYED: D2+D3+D6 | -19.5 [-58.1, +18.4] | +2, -45, -15 | -3.67 | +4.53 | +51 | 1.000 | uncertain (seeds disagree) |
| DEPLOYED+D7 without family attacks | DEPLOYED: D2+D3+D6 | +53.9 [+9.7, +105.9] | +81, +33, +48 | +4.12 | +2.30 | +42 | 0.112 | suggestive: costs more |
| DEPLOYED+D8 (no poison) | DEPLOYED: D2+D3+D6 | +81.5 [+42.3, +126.8] | -18, +152, +111 | +8.55 | +0.55 | -18 | 0.000 | uncertain (seeds disagree) |
| DEPLOYED via gate (D10) | DEPLOYED+D7 (hardened, own calibration) | +23.2 [-14.9, +63.2] | -41, +51, +4, +13, +90 | +2.75 | -1.84 | -10 | 1.000 | uncertain (seeds disagree) |
| FULL | B: tuned threshold (D1) | +60.7 [-13.8, +125.2] | +121, +117, +38, -17, +45 | -21.74 | +18.13 | +1040 | 0.684 | uncertain (seeds disagree) |
| FULL | DEPLOYED: D2+D3+D6 | +62.0 [+13.7, +102.4] | +111, +26, +97, +82, -6 | -9.34 | +26.51 | +515 | 0.096 | uncertain (seeds disagree) |

## deployed: temporal

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| DEPLOYED: D2+D3+D6 | B: tuned threshold (D1) | +186.9 [+164.8, +206.1] | +174, +208, +179 | +0.98 | +13.13 | +656 | 0.000 | convincing: costs more |
| DEPLOYED: D2+D3+D6 | B+D2+D3: review band | +147.2 [+134.1, +160.5] | +146, +150, +146 | +0.62 | +22.98 | +472 | 0.000 | convincing: costs more |
| DEPLOYED, OOD escalates allows only | DEPLOYED: D2+D3+D6 | -9.2 [-14.2, -4.8] | -9, -10, -9 | -0.62 | +0.00 | -12 | 0.000 | convincing: saves |
| DEPLOYED+D7 (hardened, own calibration) | DEPLOYED: D2+D3+D6 | +16.7 [-1.9, +43.4] | +24, +11, +16 | +1.43 | +0.87 | +6 | 0.097 | suggestive: costs more |
| FULL | B: tuned threshold (D1) | +396.1 [+360.9, +427.6] | +397, +398, +394 | -0.12 | +50.20 | +1388 | 0.000 | convincing: costs more |
| FULL | DEPLOYED: D2+D3+D6 | +209.2 [+182.0, +232.4] | +223, +190, +215 | -1.10 | +37.07 | +733 | 0.000 | convincing: costs more |

## full-minus-one: clean

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| FULL-D1 | FULL | +0.0 [+0.0, +0.0] | +0, +0, +0, +0, +0 | +0.00 | +0.00 | +0 | 1.000 | identical decisions |
| FULL-D2 | FULL | +16.6 [+9.9, +23.3] | +40, +16, +0, +23, +4 | +0.57 | +0.17 | +43 | 0.000 | convincing: costs more |
| FULL-D3 | FULL | +3.1 [-14.8, +27.4] | -4, -9, +10, +17, +2 | +1.86 | +10.03 | -102 | 1.000 | uncertain (seeds disagree) |
| FULL-D4 | FULL | -117.2 [-131.5, -100.9] | -120, -100, -122, -113, -130 | +1.14 | -21.39 | -429 | 0.000 | convincing: saves |
| FULL-D5 | FULL | +4.9 [-20.3, +34.9] | +14, +12, -12 | +3.15 | -4.28 | -89 | 1.000 | uncertain (seeds disagree) |
| FULL-D6 | FULL | -126.2 [-139.2, -114.5] | -121, -126, -127, -125, -132 | -0.79 | -19.06 | -397 | 0.000 | convincing: saves |
| FULL-D7 | FULL | -28.2 [-59.4, -1.3] | -43, +23, -86, -18, -16 | -0.71 | -4.42 | -67 | 0.144 | uncertain (seeds disagree) |
| FULL-D9 | FULL | -0.6 [-1.2, -0.2] | +0, +0, -3, +0, +0 | -0.04 | +0.00 | -1 | 0.130 | uncertain (seeds disagree) |

## full-minus-one: small_amounts

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| FULL-D1 | FULL | +0.0 [+0.0, +0.0] | +0, +0, +0, +0, +0 | +0.00 | +0.00 | +0 | 1.000 | identical decisions |
| FULL-D2 | FULL | +17.8 [+8.8, +27.1] | +28, +18, +7, +26, +11 | +0.52 | +0.17 | +50 | 0.005 | convincing: costs more |
| FULL-D3 | FULL | +43.0 [+12.0, +79.2] | +45, +17, +45, +31, +77 | +5.99 | +10.03 | -108 | 0.024 | convincing: costs more |
| FULL-D4 | FULL | -96.9 [-122.1, -67.3] | -102, -91, -104, -76, -112 | +3.23 | -21.39 | -431 | 0.000 | convincing: saves |
| FULL-D5 | FULL | +4.9 [-20.0, +35.0] | +14, +12, -11 | +3.15 | -4.28 | -89 | 1.000 | uncertain (seeds disagree) |
| FULL-D6 | FULL | -115.9 [-127.6, -105.5] | -111, -116, -119, -113, -120 | -0.10 | -19.06 | -383 | 0.000 | convincing: saves |
| FULL-D7 | FULL | +298.8 [+201.9, +403.5] | +285, +263, +280, +346, +320 | +32.42 | -4.42 | -84 | 0.000 | convincing: costs more |
| FULL-D9 | FULL | -0.8 [-1.5, -0.2] | +0, +0, -4, +0, +0 | -0.05 | +0.00 | -1 | 0.042 | uncertain (seeds disagree) |

## full-minus-one: combined

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| FULL-D1 | FULL | +0.0 [+0.0, +0.0] | +0, +0, +0, +0, +0 | +0.00 | +0.00 | +0 | 1.000 | identical decisions |
| FULL-D2 | FULL | -0.8 [-15.4, +9.9] | -4, -2, -15, +7, +10 | -0.92 | +0.17 | +33 | 1.000 | uncertain (seeds disagree) |
| FULL-D3 | FULL | +2.4 [-12.4, +20.0] | +5, +9, -6, +2, +2 | +1.68 | +10.03 | -98 | 1.000 | uncertain (seeds disagree) |
| FULL-D4 | FULL | -83.9 [-113.1, -50.0] | -83, -72, -85, -95, -84 | +4.56 | -21.39 | -433 | 0.000 | convincing: saves |
| FULL-D5 | FULL | -3.2 [-22.9, +22.6] | +11, +0, -21 | +2.50 | -4.28 | -96 | 1.000 | uncertain (seeds disagree) |
| FULL-D6 | FULL | -123.5 [-136.2, -112.2] | -120, -123, -124, -123, -129 | -0.61 | -19.06 | -393 | 0.000 | convincing: saves |
| FULL-D7 | FULL | +28.0 [-2.4, +64.1] | -32, +25, -52, +34, +165 | +4.97 | -4.42 | -69 | 0.450 | uncertain (seeds disagree) |
| FULL-D9 | FULL | +0.0 [+0.0, +0.0] | +0, +0, +0, +0, +0 | +0.00 | +0.00 | +0 | 1.000 | identical decisions |

## full-minus-one: temporal

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| FULL-D1 | FULL | +0.0 [+0.0, +0.0] | +0, +0, +0 | +0.00 | +0.00 | +0 | 1.000 | identical decisions |
| FULL-D2 | FULL | +8.9 [-4.5, +24.3] | +31, -3, -2 | +0.57 | +5.35 | -8 | 0.856 | uncertain (seeds disagree) |
| FULL-D3 | FULL | +31.6 [-14.1, +86.6] | +39, +26, +30 | +7.83 | -2.65 | -176 | 0.856 | suggestive: costs more |
| FULL-D4 | FULL | -192.5 [-220.3, -159.0] | -199, -179, -199 | +2.53 | -36.20 | -727 | 0.000 | convincing: saves |
| FULL-D6 | FULL | -149.1 [-162.6, -135.9] | -146, -155, -146 | -0.87 | -22.68 | -471 | 0.000 | convincing: saves |
| FULL-D7 | FULL | -127.1 [-149.1, -100.7] | -152, -41, -188 | +0.78 | -22.87 | -448 | 0.000 | convincing: saves |
| FULL-D9 | FULL | +0.0 [+0.0, +0.0] | +0, +0, +0 | +0.00 | +0.00 | +0 | 1.000 | identical decisions |

## proposal: clean

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| PROPOSAL: band chosen for total cost | B: tuned threshold (D1) | -20.2 [-33.4, -10.4] | -17, -21, -13, -22, -28 | -1.13 | -18.05 | +36 | 0.000 | convincing: saves |
| PROPOSAL: band chosen for total cost | B+D2+D3: review band | +0.3 [-15.9, +19.5] | -12, -4, +17, +6, -5 | +1.17 | +9.80 | -85 | 0.947 | uncertain (seeds disagree) |

## proposal: small_amounts

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| PROPOSAL: band chosen for total cost | B: tuned threshold (D1) | -15.3 [-23.4, -8.9] | -19, -22, -5, -13, -18 | -0.60 | -18.05 | +35 | 0.000 | convincing: saves |
| PROPOSAL: band chosen for total cost | B+D2+D3: review band | +5.3 [-7.2, +20.5] | -1, +5, +8, +7, +7 | +1.30 | +9.80 | -70 | 0.514 | uncertain (seeds disagree) |

## proposal: combined

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| PROPOSAL: band chosen for total cost | B: tuned threshold (D1) | -60.3 [-91.1, -35.0] | -10, -12, -143, -87, -51 | -5.47 | -18.05 | +50 | 0.000 | convincing: saves |
| PROPOSAL: band chosen for total cost | B+D2+D3: review band | +35.7 [+13.3, +61.4] | +66, -4, +6, +110, +1 | +4.66 | +9.80 | -83 | 0.001 | uncertain (seeds disagree) |

## proposal: temporal

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| PROPOSAL: band chosen for total cost | B: tuned threshold (D1) | -4.6 [-12.7, +1.6] | -15, +2, -1 | -0.17 | -11.73 | +35 | 0.198 | uncertain (seeds disagree) |
| PROPOSAL: band chosen for total cost | B+D2+D3: review band | -44.3 [-57.1, -26.4] | -44, -56, -34 | -0.53 | -1.88 | -148 | 0.000 | convincing: saves |

## poisoned training

| System | seeds | frauds blocked / reviewed / allowed | legit blocked / reviewed | cost (c_r 0.25) | cost (c_r 0) | delta cost vs B [95% CI] | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| clean-trained B (reference) | 3 | 51.3 / 0.0 / 6.7 | 37.3 / 0.0 | 104.0 | 104.0 |  |  |  |
| B: tuned threshold (D1) | 3 | 48.0 / 0.0 / 10.0 | 45.0 / 0.0 | 145.0 | 145.0 | reference |  |  |
| B+D8: sanitised training | 3 | 49.0 / 0.0 / 9.0 | 55.3 / 0.0 | 145.3 | 145.3 | +0.3 [-33.0, +36.0] | 1.000 | uncertain (seeds disagree) |
| clean-trained DEPLOYED (reference) | 3 | 14.3 / 39.3 / 4.3 | 0.0 / 467.3 | 213.0 | 86.4 |  |  |  |
| DEPLOYED: D2+D3+D6 | 3 | 9.3 / 43.7 / 5.0 | 2.7 / 562.0 | 254.0 | 102.6 | +109.0 [+70.3, +144.4] | 0.000 | convincing: costs more |
| DEPLOYED+D8 | 3 | 12.0 / 41.7 / 4.3 | 8.7 / 548.7 | 247.9 | 100.3 |  |  |  |

| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | delta reviews | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| B: tuned threshold (D1) | clean-trained B (reference) | +41.0 [+3.7, +85.3] | +47, +36, +40 | +3.33 | +7.67 | +0 | 0.102 | suggestive: costs more |
| B+D8: sanitised training | B: tuned threshold (D1) | +0.3 [-33.0, +36.0] | -12, +29, -16 | -1.00 | +10.33 | +0 | 1.000 | uncertain (seeds disagree) |
| DEPLOYED: D2+D3+D6 | clean-trained DEPLOYED (reference) | +41.0 [+17.0, +68.3] | +41, +28, +55 | +0.88 | +7.40 | +99 | 0.000 | convincing: costs more |
| DEPLOYED+D8 | DEPLOYED: D2+D3+D6 | -6.2 [-30.2, +13.3] | -7, +27, -39 | -0.77 | +5.33 | -15 | 1.000 | uncertain (seeds disagree) |

## Adversarial training, leave one attack (family) out

| condition | undefended B | hardened on all 5 | without small_amounts | without combined family | delta frauds blocked vs B [95% CI]: all / no small / no family |
|---|---|---|---|---|---|
| clean | 0.862 (s0: 0.90, s1: 0.84, s2: 0.81, s3: 0.84, s42: 0.91) | 0.859 (s0: 0.86, s1: 0.84, s2: 0.86, s3: 0.86, s42: 0.86) | 0.851 (s0: 0.83, s1: 0.84, s42: 0.88) | 0.868 (s0: 0.86, s1: 0.88, s42: 0.86) | -0.2 [-4.6, +4.0] / -2.0 [-6.3, +1.7] / -1.0 [-4.7, +2.0] |
| small_amounts | 0.203 (s0: 0.24, s1: 0.19, s2: 0.14, s3: 0.22, s42: 0.22) | 0.779 (s0: 0.79, s1: 0.78, s2: 0.74, s3: 0.81, s42: 0.78) | 0.454 (s0: 0.50, s1: 0.43, s42: 0.43) | 0.862 (s0: 0.86, s1: 0.88, s42: 0.84) | +33.4 [+22.6, +45.4] / +13.7 [+6.3, +20.7] / +37.3 [+26.0, +50.0] |
| combined | 0.441 (s0: 0.60, s1: 0.38, s2: 0.28, s3: 0.40, s42: 0.55) | 0.686 (s0: 0.62, s1: 0.71, s2: 0.72, s3: 0.72, s42: 0.66) | 0.707 (s0: 0.67, s1: 0.71, s42: 0.74) | 0.425 (s0: 0.45, s1: 0.38, s42: 0.45) | +14.2 [+9.0, +20.2] / +11.3 [+6.7, +16.7] / -5.0 [-9.7, -0.3] |
| partial_drain | 0.790 (s0: 0.83, s1: 0.76, s2: 0.74, s3: 0.76, s42: 0.86) | 0.855 (s0: 0.88, s1: 0.84, s2: 0.86, s3: 0.83, s42: 0.86) | 0.856 (s0: 0.84, s1: 0.84, s42: 0.88) | 0.845 (s0: 0.86, s1: 0.84, s42: 0.83) | +3.8 [-1.4, +9.0] / +2.3 [-2.3, +7.3] / +1.7 [-2.3, +5.7] |
| consistent_dest | 0.721 (s0: 0.76, s1: 0.74, s2: 0.66, s3: 0.67, s42: 0.78) | 0.759 (s0: 0.72, s1: 0.74, s2: 0.78, s3: 0.79, s42: 0.76) | 0.776 (s0: 0.74, s1: 0.79, s42: 0.79) | 0.603 (s0: 0.66, s1: 0.59, s42: 0.57) | +2.2 [-3.8, +8.2] / +1.0 [-4.7, +6.7] / -9.0 [-15.7, -3.0] |

Cells: mean recall of the auto-block rule (per seed in brackets).

## Analyst accuracy needed for a review system to beat B: clean

| System | c_r | analyst accuracy needed to beat B, per seed |
|---|---|---|
| B+D2+D3: review band | 0.0 | 0: 0.821; 1: 0.777; 2: 0.772; 3: 0.820; 42: 0.852 |
| B+D2+D3: review band | 0.25 | 0: 0.886; 1: 0.859; 2: 0.889; 3: 0.877; 42: 0.938 |
| DEPLOYED: D2+D3+D6 | 0.0 | 0: 0.941; 1: 0.913; 2: 0.892; 3: 0.922; 42: 0.935 |
| DEPLOYED: D2+D3+D6 | 0.25 | 0: never; 1: never; 2: never; 3: never; 42: never |
| PROPOSAL: band chosen for total cost | 0.0 | 0: 0.619; 1: 0.677; 2: 0.349; 3: 0.494; 42: 0.708 |
| PROPOSAL: band chosen for total cost | 0.25 | 0: 0.729; 1: 0.806; 2: 0.442; 3: 0.601; 42: 0.799 |
| FULL | 0.0 | 0: 0.936; 1: 0.938; 2: 0.950; 3: 0.953; 42: 0.951 |
| FULL | 0.25 | 0: never; 1: never; 2: never; 3: never; 42: never |

## Analyst accuracy needed for a review system to beat B: combined

| System | c_r | analyst accuracy needed to beat B, per seed |
|---|---|---|
| B+D2+D3: review band | 0.0 | 0: 0.876; 1: 0.578; 2: 0.532; 3: 0.741; 42: 0.737 |
| B+D2+D3: review band | 0.25 | 0: 0.929; 1: 0.643; 2: 0.626; 3: 0.797; 42: 0.808 |
| DEPLOYED: D2+D3+D6 | 0.0 | 0: 0.916; 1: 0.742; 2: 0.699; 3: 0.859; 42: 0.819 |
| DEPLOYED: D2+D3+D6 | 0.25 | 0: never; 1: 0.886; 2: 0.851; 3: never; 42: 0.960 |
| PROPOSAL: band chosen for total cost | 0.0 | 0: 0.837; 1: 0.504; 2: 0.133; 3: 0.586; 42: 0.845 |
| PROPOSAL: band chosen for total cost | 0.25 | 0: 0.899; 1: 0.556; 2: 0.184; 3: 0.649; 42: 0.905 |
| FULL | 0.0 | 0: 0.856; 1: 0.796; 2: 0.758; 3: 0.794; 42: 0.857 |
| FULL | 0.25 | 0: never; 1: 0.973; 2: 0.937; 3: 0.981; 42: never |

## Sensitivity to review cost and analyst accuracy: clean

| System (vs B: tuned threshold (D1)) | a | c_r = 0 | 0.05 | 0.1 | 0.25 | 0.5 | 1.0 | break-even c_r [95% CI] |
|---|---|---|---|---|---|---|---|---|
| B+D2+D3: review band | 0.8 | +2 | +8 | +14 | +33* | +63* | +123* |  |
| B+D2+D3: review band | 0.9 | -33* | -27* | -21 | -3 | +27* | +88* |  |
| B+D2+D3: review band | 0.95 | -51* | -45* | -39* | -21 | +10 | +70* | 0.450 [0.264, 0.687] |
| B+D2+D3: review band | 0.99 | -65* | -59* | -53* | -35* | -5 | +56* |  |
| B+D5: ensemble router | 0.8 | -19 | -11 | -3 | +20 | +60* | +139* |  |
| B+D5: ensemble router | 0.9 | -42* | -35* | -27* | -3 | +36* | +115* |  |
| B+D5: ensemble router | 0.95 | -54* | -46* | -38* | -15 | +25 | +104* | 0.341 [0.179, 0.550] |
| B+D5: ensemble router | 0.99 | -63* | -55* | -48* | -24 | +15 | +94* |  |
| B+D6: OOD router | 0.8 | +108* | +129* | +149* | +211* | +314* | +519* |  |
| B+D6: OOD router | 0.9 | +50* | +71* | +91* | +153* | +256* | +461* |  |
| B+D6: OOD router | 0.95 | +21* | +42* | +62* | +124* | +226* | +432* | -0.052 [-0.074, -0.019] |
| B+D6: OOD router | 0.99 | -2 | +18* | +39* | +101* | +203* | +409* |  |
| DEPLOYED: D2+D3+D6 | 0.8 | +105* | +132* | +158* | +236* | +367* | +629* |  |
| DEPLOYED: D2+D3+D6 | 0.9 | +17 | +44* | +70* | +148* | +279* | +541* |  |
| DEPLOYED: D2+D3+D6 | 0.95 | -27* | -0 | +26 | +104* | +235* | +497* | 0.049 [0.002, 0.105] |
| DEPLOYED: D2+D3+D6 | 0.99 | -62* | -36* | -9 | +69* | +200* | +462* |  |
| FULL | 0.8 | +202* | +253* | +305* | +460* | +719* | +1236* |  |
| FULL | 0.9 | +63* | +115* | +166* | +322* | +580* | +1097* |  |
| FULL | 0.95 | -6 | +45 | +97* | +252* | +511* | +1028* | 0.006 [-0.036, 0.050] |
| FULL | 0.99 | -62* | -10 | +42 | +197* | +455* | +972* |  |

`*`: 95% CI of the seed-averaged paired difference excludes 0.

## Sensitivity to review cost and analyst accuracy: combined

| System (vs B: tuned threshold (D1)) | a | c_r = 0 | 0.05 | 0.1 | 0.25 | 0.5 | 1.0 | break-even c_r [95% CI] |
|---|---|---|---|---|---|---|---|---|
| B+D2+D3: review band | 0.8 | -59* | -52* | -46* | -26 | +7 | +74* |  |
| B+D2+D3: review band | 0.9 | -106* | -99* | -92* | -73* | -40* | +27 |  |
| B+D2+D3: review band | 0.95 | -129* | -123* | -116* | -96* | -63* | +3 | 0.915 [0.647, 1.221] |
| B+D2+D3: review band | 0.99 | -148* | -141* | -135* | -115* | -82* | -16 |  |
| B+D5: ensemble router | 0.8 | -68* | -60* | -51* | -24 | +20 | +108* |  |
| B+D5: ensemble router | 0.9 | -110* | -102* | -93* | -66* | -22 | +66* |  |
| B+D5: ensemble router | 0.95 | -131* | -123* | -114* | -87* | -43 | +45 | 0.725 [0.479, 1.001] |
| B+D5: ensemble router | 0.99 | -148* | -139* | -131* | -104* | -60* | +28 |  |
| B+D6: OOD router | 0.8 | +80* | +100* | +121* | +182* | +284* | +488* |  |
| B+D6: OOD router | 0.9 | +25* | +45* | +66* | +127* | +229* | +433* |  |
| B+D6: OOD router | 0.95 | -3 | +18 | +38* | +99* | +201* | +405* | 0.006 [-0.035, 0.053] |
| B+D6: OOD router | 0.99 | -25* | -4 | +16 | +77* | +179* | +383* |  |
| DEPLOYED: D2+D3+D6 | 0.8 | +0 | +26 | +53* | +131* | +262* | +525* |  |
| DEPLOYED: D2+D3+D6 | 0.9 | -88* | -62* | -36 | +43 | +174* | +436* |  |
| DEPLOYED: D2+D3+D6 | 0.95 | -132* | -106* | -80* | -1 | +130* | +392* | 0.241 [0.161, 0.330] |
| DEPLOYED: D2+D3+D6 | 0.99 | -168* | -142* | -115* | -37 | +94* | +357* |  |
| FULL | 0.8 | +18 | +70* | +122* | +278* | +538* | +1058* |  |
| FULL | 0.9 | -127* | -75* | -23 | +133* | +393* | +913* |  |
| FULL | 0.95 | -199* | -147* | -95* | +61 | +321* | +841* | 0.192 [0.129, 0.263] |
| FULL | 0.99 | -257* | -205* | -153* | +3 | +263* | +783* |  |

`*`: 95% CI of the seed-averaged paired difference excludes 0.

## Sensitivity to review cost and analyst accuracy: small_amounts

| System (vs B: tuned threshold (D1)) | a | c_r = 0 | 0.05 | 0.1 | 0.25 | 0.5 | 1.0 | break-even c_r [95% CI] |
|---|---|---|---|---|---|---|---|---|
| B+D2+D3: review band | 0.8 | -18* | -12 | -7 | +9 | +35* | +87* |  |
| B+D2+D3: review band | 0.9 | -37* | -32* | -27* | -11 | +15 | +68* |  |
| B+D2+D3: review band | 0.95 | -47* | -42* | -36* | -21* | +6 | +58* | 0.510 [0.370, 0.668] |
| B+D2+D3: review band | 0.99 | -55* | -49* | -44* | -28* | -2 | +50* |  |
| B+D5: ensemble router | 0.8 | -14 | -6 | +2 | +25 | +65* | +143* |  |
| B+D5: ensemble router | 0.9 | -36* | -29* | -21 | +3 | +42* | +121* |  |
| B+D5: ensemble router | 0.95 | -48* | -40* | -32* | -8 | +31* | +109* | 0.309 [0.152, 0.512] |
| B+D5: ensemble router | 0.99 | -57* | -49* | -41* | -17 | +22 | +100* |  |
| B+D6: OOD router | 0.8 | +49* | +69* | +89* | +148* | +247* | +444* |  |
| B+D6: OOD router | 0.9 | +7 | +26 | +46* | +105* | +204* | +402* |  |
| B+D6: OOD router | 0.95 | -15 | +5 | +25 | +84* | +183* | +380* | 0.037 [-0.035, 0.133] |
| B+D6: OOD router | 0.99 | -32* | -12 | +8 | +67* | +166* | +363* |  |
| DEPLOYED: D2+D3+D6 | 0.8 | +33 | +58* | +83* | +158* | +282* | +531* |  |
| DEPLOYED: D2+D3+D6 | 0.9 | -29 | -4 | +21 | +96* | +220* | +469* |  |
| DEPLOYED: D2+D3+D6 | 0.95 | -60* | -35* | -10 | +65* | +189* | +438* | 0.119 [0.051, 0.205] |
| DEPLOYED: D2+D3+D6 | 0.99 | -84* | -60* | -35 | +40 | +164* | +413* |  |
| FULL | 0.8 | -185* | -134* | -83 | +71 | +328* | +841* |  |
| FULL | 0.9 | -317* | -265* | -214* | -60 | +197* | +710* |  |
| FULL | 0.95 | -382* | -331* | -279* | -126* | +131* | +644* | 0.374 [0.268, 0.492] |
| FULL | 0.99 | -434* | -383* | -332* | -178* | +79 | +592* |  |

`*`: 95% CI of the seed-averaged paired difference excludes 0.

## Sensitivity to review cost and analyst accuracy: temporal

| System (vs B: tuned threshold (D1)) | a | c_r = 0 | 0.05 | 0.1 | 0.25 | 0.5 | 1.0 | break-even c_r [95% CI] |
|---|---|---|---|---|---|---|---|---|
| B+D2+D3: review band | 0.8 | +58* | +67* | +77* | +104* | +150* | +242* |  |
| B+D2+D3: review band | 0.9 | +15 | +24* | +34* | +61* | +107* | +199* |  |
| B+D2+D3: review band | 0.95 | -6 | +3 | +12 | +40* | +86* | +177* | 0.038 [-0.033, 0.130] |
| B+D2+D3: review band | 0.99 | -23* | -14* | -5 | +23* | +68* | +160* |  |
| B+D6: OOD router | 0.8 | +124* | +149* | +173* | +246* | +367* | +610* |  |
| B+D6: OOD router | 0.9 | +59* | +84* | +108* | +181* | +302* | +545* |  |
| B+D6: OOD router | 0.95 | +27* | +51* | +75* | +148* | +270* | +512* | -0.055 [-0.068, -0.039] |
| B+D6: OOD router | 0.99 | +1 | +25* | +49* | +122* | +244* | +486* |  |
| DEPLOYED: D2+D3+D6 | 0.8 | +175* | +208* | +240* | +339* | +503* | +831* |  |
| DEPLOYED: D2+D3+D6 | 0.9 | +74* | +106* | +139* | +238* | +401* | +729* |  |
| DEPLOYED: D2+D3+D6 | 0.95 | +23* | +56* | +89* | +187* | +351* | +679* | -0.035 [-0.055, -0.008] |
| DEPLOYED: D2+D3+D6 | 0.99 | -18* | +15 | +48* | +146* | +310* | +638* |  |
| FULL | 0.8 | +308* | +378* | +447* | +655* | +1002* | +1696* |  |
| FULL | 0.9 | +135* | +205* | +274* | +482* | +830* | +1524* |  |
| FULL | 0.95 | +49* | +118* | +188* | +396* | +743* | +1437* | -0.036 [-0.052, -0.014] |
| FULL | 0.99 | -20 | +49* | +119* | +327* | +674* | +1368* |  |

`*`: 95% CI of the seed-averaged paired difference excludes 0.

## Where each defense moves transactions relative to B (clean; mean per seed)

| system | fraud: allowed -> blocked | fraud: allowed -> reviewed | fraud: blocked -> allowed | fraud: blocked -> reviewed | legit: allowed -> blocked | legit: allowed -> reviewed | legit: blocked -> allowed | legit: blocked -> reviewed |
|---|---|---|---|---|---|---|---|---|
| B+D2+D3: review band | 0.0 | 3.6 | 0.0 | 22.4 | 0.0 | 62.4 | 0.0 | 32.6 |
| B+D4: conformal router | 0.0 | 0.6 | 0.0 | 0.0 | 0.0 | 417.0 | 0.0 | 0.0 |
| B+D5: ensemble router | 0.0 | 3.7 | 0.0 | 4.7 | 0.0 | 120.3 | 0.0 | 29.0 |
| B+D6: OOD router | 0.0 | 0.6 | 0.0 | 18.4 | 0.0 | 389.8 | 0.0 | 2.0 |
| B+D7: hardened model | 3.0 | 0.0 | 3.2 | 0.0 | 40.8 | 0.0 | 20.4 | 0.0 |
| B+D9: segment caps | 0.0 | 0.0 | 5.4 | 0.0 | 0.0 | 0.0 | 19.0 | 0.0 |
| DEPLOYED: D2+D3+D6 | 0.0 | 3.8 | 0.0 | 35.8 | 0.0 | 451.8 | 0.0 | 32.6 |
| FULL | 0.6 | 5.2 | 1.4 | 34.0 | 1.0 | 965.6 | 3.6 | 29.0 |
| PROPOSAL: band chosen for total cost | 0.0 | 1.4 | 0.0 | 4.0 | 0.4 | 11.0 | 0.0 | 20.0 |


## Where each defense moves transactions relative to B (combined; mean per seed)

| system | fraud: allowed -> blocked | fraud: allowed -> reviewed | fraud: blocked -> allowed | fraud: blocked -> reviewed | legit: allowed -> blocked | legit: allowed -> reviewed | legit: blocked -> allowed | legit: blocked -> reviewed |
|---|---|---|---|---|---|---|---|---|
| B+D2+D3: review band | 0.0 | 12.0 | 0.0 | 25.4 | 0.0 | 62.4 | 0.0 | 32.6 |
| B+D4: conformal router | 0.0 | 2.6 | 0.0 | 0.0 | 0.0 | 417.0 | 0.0 | 0.0 |
| B+D5: ensemble router | 0.0 | 12.3 | 0.0 | 14.7 | 0.0 | 120.3 | 0.0 | 29.0 |
| B+D6: OOD router | 0.0 | 2.8 | 0.0 | 13.0 | 0.0 | 389.8 | 0.0 | 2.0 |
| B+D7: hardened model | 15.0 | 0.0 | 0.8 | 0.0 | 40.8 | 0.0 | 20.4 | 0.0 |
| B+D9: segment caps | 0.0 | 0.0 | 13.8 | 0.0 | 0.0 | 0.0 | 19.0 | 0.0 |
| DEPLOYED: D2+D3+D6 | 0.0 | 14.4 | 0.0 | 25.6 | 0.0 | 451.8 | 0.0 | 32.6 |
| FULL | 2.2 | 21.8 | 0.0 | 23.4 | 1.0 | 965.6 | 3.6 | 29.0 |
| PROPOSAL: band chosen for total cost | 0.0 | 6.4 | 0.0 | 12.2 | 0.4 | 11.0 | 0.0 | 20.0 |


## CASH_OUT test frauds (the poisoned pattern)

| condition | system | target_frauds | blocked | reviewed | allowed |
|---|---|---|---|---|---|
| clean | B+D8: sanitised training (no poison) | 32.0 | 24.0 | 0.0 | 8.0 |
| clean | B: tuned threshold (D1) | 32.0 | 24.8 | 0.0 | 7.2 |
| clean | DEPLOYED+D8 (no poison) | 32.0 | 7.7 | 17.3 | 7.0 |
| clean | DEPLOYED: D2+D3+D6 | 32.0 | 6.6 | 21.2 | 4.2 |
| poisoned | B+D2+D3: review band | 32.0 | 1.0 | 25.3 | 5.7 |
| poisoned | B+D2: calibrated Bayes threshold | 32.0 | 23.0 | 0.0 | 9.0 |
| poisoned | B+D3 on raw score (no D2) | 32.0 | 0.0 | 25.3 | 6.7 |
| poisoned | B+D4: conformal router | 32.0 | 23.0 | 0.3 | 8.7 |
| poisoned | B+D5: ensemble router | 32.0 | 21.3 | 5.7 | 5.0 |
| poisoned | B+D6: OOD router | 32.0 | 19.0 | 5.7 | 7.3 |
| poisoned | B+D8: sanitised training | 32.0 | 23.3 | 0.0 | 8.7 |
| poisoned | B+D9: segment caps | 32.0 | 16.7 | 0.0 | 15.3 |
| poisoned | B+placebo(D4 volume) | 32.0 | 8.3 | 18.3 | 5.3 |
| poisoned | B+placebo(D5 volume) | 32.0 | 5.0 | 20.3 | 6.7 |
| poisoned | B+placebo(D6 volume) | 32.0 | 0.0 | 29.0 | 3.0 |
| poisoned | B: tuned threshold (D1) | 32.0 | 23.0 | 0.0 | 9.0 |
| poisoned | DEPLOYED+D8 | 32.0 | 4.3 | 23.3 | 4.3 |
| poisoned | DEPLOYED, OOD escalates allows only | 32.0 | 1.0 | 26.0 | 5.0 |
| poisoned | DEPLOYED: D2+D3+D6 | 32.0 | 0.3 | 26.7 | 5.0 |
| poisoned | PROPOSAL: band chosen for total cost | 32.0 | 13.0 | 12.3 | 6.7 |
| poisoned | S0: threshold 0.5 | 32.0 | 25.3 | 0.0 | 6.7 |
| poisoned | band only at DEPLOYED's review volume | 32.0 | 0.0 | 26.3 | 5.7 |
| poisoned | clean-trained B (reference) | 32.0 | 25.7 | 0.0 | 6.3 |
| poisoned | clean-trained DEPLOYED (reference) | 32.0 | 6.0 | 21.7 | 4.3 |


## Release gate (D10): champion = base, challenger = hardened, per seed

| seed | split | verdict | PR-AUC | recall | combined-attack recall | worst FPR disparity | failed |
|---|---|---|---|---|---|---|---|
| 0 | test | hold | 0.872 -> 0.877 | 0.897 -> 0.862 | 0.569 -> 0.638 | 4.710 -> 5.771 | recall at own threshold (within noise); worst FPR disparity |
| 0 | val | hold | 0.883 -> 0.788 | 0.949 -> 0.881 | 0.559 -> 0.593 | 4.018 -> 4.823 | test PR-AUC; recall at own threshold (within noise); worst FPR disparity |
| 1 | test | hold | 0.878 -> 0.851 | 0.845 -> 0.845 | 0.362 -> 0.655 | 4.622 -> 4.902 | test PR-AUC (within noise); worst FPR disparity |
| 1 | val | hold | 0.875 -> 0.755 | 0.915 -> 0.831 | 0.271 -> 0.593 | 4.544 -> 5.193 | test PR-AUC; recall at own threshold (within noise); worst FPR disparity |
| 2 | test | hold | 0.851 -> 0.839 | 0.810 -> 0.862 | 0.293 -> 0.724 | 4.605 -> 6.015 | test PR-AUC (within noise); worst FPR disparity |
| 2 | val | hold | 0.842 -> 0.748 | 0.898 -> 0.915 | 0.186 -> 0.644 | 5.022 -> 5.347 | test PR-AUC (within noise); worst FPR disparity |
| 3 | test | hold | 0.861 -> 0.835 | 0.845 -> 0.862 | 0.362 -> 0.707 | 4.485 -> 5.921 | test PR-AUC (within noise); worst FPR disparity |
| 3 | val | hold | 0.841 -> 0.771 | 0.898 -> 0.898 | 0.288 -> 0.644 | 4.472 -> 4.886 | test PR-AUC (within noise); worst FPR disparity |
| 42 | test | hold | 0.889 -> 0.834 | 0.914 -> 0.862 | 0.552 -> 0.655 | 4.187 -> 5.879 | test PR-AUC (within noise); recall at own threshold (within noise); worst FPR disparity |
| 42 | val | hold | 0.886 -> 0.786 | 0.949 -> 0.898 | 0.525 -> 0.559 | 4.441 -> 5.020 | test PR-AUC; recall at own threshold (within noise); worst FPR disparity |

## Router signals given the score

| seed | signal | test log-loss delta [95% CI] | AUC score-only -> +signal | matched AUC: clean frauds | combined | small_amounts | flagged clean -> combined (McNemar p) | legit flag rate |
|---|---|---|---|---|---|---|---|---|
| 42 | ood_score | +0.00002 [-0.00010, +0.00014] | 0.9846 -> 0.9845 | 0.57 [0.39, 0.86] | 0.74 [0.62, 0.83] | 0.64 [0.56, 0.72] | 19 -> 17 (0.500) | 0.0084 |
| 42 | log_ensemble_std | -0.00009 [-0.00021, +0.00003] | 0.9846 -> 0.9836 | 0.55 [0.44, 0.99] | 0.47 [0.40, 0.59] | 0.45 [0.36, 0.56] | 8 -> 19 (0.027) | 0.0026 |
| 0 | ood_score | -0.00002 [-0.00012, +0.00008] | 0.9824 -> 0.9823 | 0.66 [0.45, 0.86] | 0.79 [0.66, 0.87] | 0.63 [0.53, 0.72] | 18 -> 16 (0.500) | 0.0087 |
| 0 | log_ensemble_std | -0.00011 [-0.00027, +0.00006] | 0.9824 -> 0.9822 | 0.55 [0.39, 0.99] | 0.62 [0.49, 0.73] | 0.47 [0.36, 0.57] | 7 -> 27 (0.001) | 0.0036 |
| 1 | ood_score | -0.00004 [-0.00015, +0.00007] | 0.9982 -> 0.9976 | 0.69 [0.46, 0.83] | 0.73 [0.62, 0.83] | 0.64 [0.54, 0.73] | 18 -> 15 (0.250) | 0.0089 |
| 1 | log_ensemble_std | -0.00001 [-0.00017, +0.00015] | 0.9982 -> 0.9981 | 0.54 [0.41, 0.98] | 0.50 [0.39, 0.60] | 0.39 [0.31, 0.55] | 10 -> 35 (0.000) | 0.0038 |

## Validation-resampling (pipeline) bootstrap, a = 0.95

| condition | system | c_r | mean delta vs B [95% CI] | share of replicates cheaper than B | per seed |
|---|---|---|---|---|---|
| clean | B+D2+D3: review band | 0.0 | -40.8 [-64.9, -17.9] | 1.00 | {0: -36.35275010108948, 1: -51.66199986457825, 42: -34.34675010204315} |
| clean | B+D2+D3: review band | 0.25 | -10.2 [-34.7, +20.6] | 0.82 | {0: -7.2564999389648435, 1: -15.59324987411499, 42: -7.620500087738037} |
| clean | B+D2+D3: review band | 1.0 | +81.7 [+27.6, +168.0] | 0.00 | {0: 80.03225036621093, 1: 92.61300052642822, 42: 72.55824987411499} |
| clean | B+D2: calibrated Bayes threshold | 0.0 | -1.2 [-10.0, +1.7] | 0.32 | {0: 0.28, 1: -3.97, 42: 0.025} |
| clean | B+D2: calibrated Bayes threshold | 0.25 | -1.2 [-10.0, +1.7] | 0.32 | {0: 0.28, 1: -3.97, 42: 0.025} |
| clean | B+D2: calibrated Bayes threshold | 1.0 | -1.2 [-10.0, +1.7] | 0.32 | {0: 0.28, 1: -3.97, 42: 0.025} |
| clean | B+D4: conformal router | 0.0 | +16.5 [-2.3, +42.9] | 0.06 | {0: 10.793250350952148, 1: 16.572000274658205, 42: 22.188000564575194} |
| clean | B+D4: conformal router | 0.25 | +164.8 [+94.0, +322.8] | 0.00 | {0: 179.14575012207033, 1: 157.44825008392334, 42: 157.71925022125245} |
| clean | B+D4: conformal router | 1.0 | +609.5 [+346.1, +1186.1] | 0.00 | {0: 684.2032485961914, 1: 580.0770018005371, 42: 564.3129981994629} |
| clean | B+D5: ensemble router | 0.0 | -56.7 [-79.2, -35.5] | 1.00 | {0: -55.82050013542175, 1: -72.48324974060058, 42: -41.780750045776365} |
| clean | B+D5: ensemble router | 0.25 | -17.3 [-38.9, +2.7] | 0.94 | {0: -13.998000297546387, 1: -26.98449987411499, 42: -10.828249816894532} |
| clean | B+D5: ensemble router | 1.0 | +101.0 [+75.4, +122.1] | 0.00 | {0: 111.46949966430664, 1: 109.51174911499024, 42: 82.02925052642823} |
| clean | B+D6: OOD router | 0.0 | +19.6 [+9.9, +28.8] | 0.01 | {0: 21.358250045776366, 1: 15.765750122070312, 42: 21.762249755859376} |
| clean | B+D6: OOD router | 0.25 | +121.8 [+107.8, +135.6] | 0.00 | {0: 123.2307502746582, 1: 120.4420002746582, 42: 121.68974990844727} |
| clean | B+D6: OOD router | 1.0 | +428.3 [+397.6, +459.6] | 0.00 | {0: 428.8482489013672, 1: 434.47074966430665, 42: 421.47225021362306} |
| clean | B+D7: hardened model | 0.0 | +16.8 [-17.0, +45.4] | 0.14 | {0: 0.33, 1: 14.02, 42: 36.105} |
| clean | B+D7: hardened model | 0.25 | +16.8 [-17.0, +45.4] | 0.14 | {0: 0.33, 1: 14.02, 42: 36.105} |
| clean | B+D7: hardened model | 1.0 | +16.8 [-17.0, +45.4] | 0.14 | {0: 0.33, 1: 14.02, 42: 36.105} |
| clean | B+D9: segment caps | 0.0 | +30.1 [-0.4, +78.8] | 0.03 | {0: 28.42, 1: 29.775, 42: 31.96} |
| clean | B+D9: segment caps | 0.25 | +30.1 [-0.4, +78.8] | 0.03 | {0: 28.42, 1: 29.775, 42: 31.96} |
| clean | B+D9: segment caps | 1.0 | +30.1 [-0.4, +78.8] | 0.03 | {0: 28.42, 1: 29.775, 42: 31.96} |
| clean | DEPLOYED+D7 (hardened, own calibration) | 0.0 | +9.1 [-22.5, +36.6] | 0.25 | {0: 8.625749874114991, 1: -12.242249774932862, 42: 31.035500144958498} |
| clean | DEPLOYED+D7 (hardened, own calibration) | 0.25 | +135.1 [+104.1, +163.8] | 0.00 | {0: 128.41449913024903, 1: 129.446499710083, 42: 147.54299980163574} |
| clean | DEPLOYED+D7 (hardened, own calibration) | 1.0 | +513.1 [+448.1, +578.0] | 0.00 | {0: 487.780753326416, 1: 554.5127520751953, 42: 497.065499420166} |
| clean | DEPLOYED, OOD escalates allows only | 0.0 | -23.9 [-46.4, -3.7] | 0.99 | {0: -18.85099925994873, 1: -35.27674966812134, 42: -17.683749799728393} |
| clean | DEPLOYED, OOD escalates allows only | 0.25 | +103.4 [+78.2, +131.6] | 0.00 | {0: 106.82650062561035, 1: 100.14700019836425, 42: 103.33999938964844} |
| clean | DEPLOYED, OOD escalates allows only | 1.0 | +485.6 [+416.8, +559.7] | 0.00 | {0: 483.85899795532225, 1: 506.41824935913087, 42: 466.4112515258789} |
| clean | DEPLOYED: D2+D3+D6 | 0.0 | -16.7 [-39.1, +4.1] | 0.93 | {0: -11.180749607086181, 1: -28.82399978637695, 42: -9.978249740600585} |
| clean | DEPLOYED: D2+D3+D6 | 0.25 | +114.6 [+89.5, +145.9] | 0.00 | {0: 118.62550048828125, 1: 110.01099983215332, 42: 115.12299980163574} |
| clean | DEPLOYED: D2+D3+D6 | 1.0 | +508.3 [+440.7, +587.6] | 0.00 | {0: 508.044248046875, 1: 526.5160000610351, 42: 490.4267510986328} |
| clean | S0: threshold 0.5 | 0.0 | +7.1 [-15.1, +22.0] | 0.15 | {0: 10.27, 1: 1.64, 42: 9.31} |
| clean | S0: threshold 0.5 | 0.25 | +7.1 [-15.1, +22.0] | 0.15 | {0: 10.27, 1: 1.64, 42: 9.31} |
| clean | S0: threshold 0.5 | 1.0 | +7.1 [-15.1, +22.0] | 0.15 | {0: 10.27, 1: 1.64, 42: 9.31} |
| combined | B+D2+D3: review band | 0.0 | -109.9 [-189.6, -29.1] | 1.00 | {0: -71.93774940490722, 1: -159.81700050354004, 42: -97.95175006866455} |
| combined | B+D2+D3: review band | 0.25 | -75.6 [-141.1, -10.3] | 1.00 | {0: -39.683999404907226, 1: -119.5257501220703, 42: -67.67800003051758} |
| combined | B+D2+D3: review band | 1.0 | +27.2 [-40.4, +101.0] | 0.23 | {0: 57.077250442504884, 1: 1.3479994964599609, 42: 23.143249893188475} |
| combined | B+D2: calibrated Bayes threshold | 0.0 | -6.8 [-22.7, +0.7] | 0.69 | {0: -1.92, 1: -10.37, 42: -8.025} |
| combined | B+D2: calibrated Bayes threshold | 0.25 | -6.8 [-22.7, +0.7] | 0.69 | {0: -1.92, 1: -10.37, 42: -8.025} |
| combined | B+D2: calibrated Bayes threshold | 1.0 | -6.8 [-22.7, +0.7] | 0.69 | {0: -1.92, 1: -10.37, 42: -8.025} |
| combined | B+D4: conformal router | 0.0 | -25.7 [-82.6, +4.3] | 0.94 | {0: -54.41425037384033, 1: -20.572998542785644, 42: -2.2270004653930666} |
| combined | B+D4: conformal router | 0.25 | +123.6 [+58.6, +258.4] | 0.00 | {0: 115.65949981689454, 1: 121.28075035095215, 42: 133.94674896240235} |
| combined | B+D4: conformal router | 1.0 | +571.7 [+317.2, +1109.5] | 0.00 | {0: 625.8807485961914, 1: 546.8420007324219, 42: 542.4679988098145} |
| combined | B+D5: ensemble router | 0.0 | -137.7 [-195.2, -70.2] | 1.00 | {0: -121.93300041198731, 1: -192.64575092315673, 42: -98.49074962615967} |
| combined | B+D5: ensemble router | 0.25 | -93.5 [-149.1, -27.4] | 1.00 | {0: -75.09175033569336, 1: -140.87825088500978, 42: -64.66824966430664} |
| combined | B+D5: ensemble router | 1.0 | +38.9 [-19.4, +99.8] | 0.08 | {0: 65.4320011138916, 1: 14.424249267578125, 42: 36.79924980163574} |
| combined | B+D6: OOD router | 0.0 | -2.5 [-22.5, +14.7] | 0.58 | {0: 2.8157496643066406, 1: -5.234248886108398, 42: -5.082749099731445} |
| combined | B+D6: OOD router | 0.25 | +99.0 [+77.7, +118.9] | 0.00 | {0: 104.04199966430664, 1: 98.6920004272461, 42: 94.32225082397461} |
| combined | B+D6: OOD router | 1.0 | +403.6 [+371.9, +436.7] | 0.00 | {0: 407.7207489013672, 1: 410.47074920654296, 42: 392.53725006103514} |
| combined | B+D7: hardened model | 0.0 | -91.1 [-156.0, -27.9] | 1.00 | {0: -58.37, 1: -144.63, 42: -70.295} |
| combined | B+D7: hardened model | 0.25 | -91.1 [-156.0, -27.9] | 1.00 | {0: -58.37, 1: -144.63, 42: -70.295} |
| combined | B+D7: hardened model | 1.0 | -91.1 [-156.0, -27.9] | 1.00 | {0: -58.37, 1: -144.63, 42: -70.295} |
| combined | B+D9: segment caps | 0.0 | +125.3 [+71.3, +188.4] | 0.00 | {0: 143.77, 1: 145.425, 42: 86.61} |
| combined | B+D9: segment caps | 0.25 | +125.3 [+71.3, +188.4] | 0.00 | {0: 143.77, 1: 145.425, 42: 86.61} |
| combined | B+D9: segment caps | 1.0 | +125.3 [+71.3, +188.4] | 0.00 | {0: 143.77, 1: 145.425, 42: 86.61} |
| combined | DEPLOYED+D7 (hardened, own calibration) | 0.0 | -114.4 [-180.0, -46.2] | 1.00 | {0: -80.09675086975098, 1: -179.54975101470947, 42: -83.63449977874755} |
| combined | DEPLOYED+D7 (hardened, own calibration) | 0.25 | +10.6 [-54.1, +78.6] | 0.42 | {0: 39.13074966430664, 1: -38.43975036621094, 42: 31.23800003051758} |
| combined | DEPLOYED+D7 (hardened, own calibration) | 1.0 | +385.9 [+307.0, +476.1] | 0.00 | {0: 396.8132531738281, 1: 384.8902520751953, 42: 375.8554986572266} |
| combined | DEPLOYED, OOD escalates allows only | 0.0 | -109.3 [-183.1, -30.9] | 1.00 | {0: -66.2159995651245, 1: -157.6342501449585, 42: -104.08874988555908} |
| combined | DEPLOYED, OOD escalates allows only | 0.25 | +22.1 [-45.1, +90.6] | 0.29 | {0: 62.92899955749512, 1: -17.614249877929687, 42: 21.082501068115235} |
| combined | DEPLOYED, OOD escalates allows only | 1.0 | +416.5 [+337.7, +509.0] | 0.00 | {0: 450.36399810791016, 1: 402.445749206543, 42: 396.5962521362305} |
| combined | DEPLOYED: D2+D3+D6 | 0.0 | -107.7 [-178.6, -28.5] | 1.00 | {0: -64.22324935913086, 1: -156.56400032043456, 42: -102.19324954986573} |
| combined | DEPLOYED: D2+D3+D6 | 0.25 | +24.8 [-41.5, +93.1] | 0.26 | {0: 66.21174934387207, 1: -15.823999938964844, 42: 24.15050033569336} |
| combined | DEPLOYED: D2+D3+D6 | 1.0 | +422.4 [+338.7, +518.7] | 0.00 | {0: 457.516748046875, 1: 406.39599975585935, 42: 403.1817514038086} |
| combined | S0: threshold 0.5 | 0.0 | -57.1 [-117.5, +2.0] | 0.96 | {0: -24.18, 1: -101.06, 42: -46.09} |
| combined | S0: threshold 0.5 | 0.25 | -57.1 [-117.5, +2.0] | 0.96 | {0: -24.18, 1: -101.06, 42: -46.09} |
| combined | S0: threshold 0.5 | 1.0 | -57.1 [-117.5, +2.0] | 0.96 | {0: -24.18, 1: -101.06, 42: -46.09} |
| small_amounts | B+D2+D3: review band | 0.0 | -38.2 [-60.6, -20.6] | 1.00 | {0: -43.11524978637695, 1: -35.74700119018555, 42: -35.67175064086914} |
| small_amounts | B+D2+D3: review band | 0.25 | -10.2 [-34.1, +18.2] | 0.77 | {0: -16.275250244140626, 1: -2.770751190185547, 42: -11.43300048828125} |
| small_amounts | B+D2+D3: review band | 1.0 | +73.9 [+13.7, +165.1] | 0.00 | {0: 64.2447492980957, 1: 96.15799774169922, 42: 61.28324981689453} |
| small_amounts | B+D2: calibrated Bayes threshold | 0.0 | +0.3 [-3.4, +3.0] | 0.05 | {0: 0.28, 1: 0.38, 42: 0.225} |
| small_amounts | B+D2: calibrated Bayes threshold | 0.25 | +0.3 [-3.4, +3.0] | 0.05 | {0: 0.28, 1: 0.38, 42: 0.225} |
| small_amounts | B+D2: calibrated Bayes threshold | 1.0 | +0.3 [-3.4, +3.0] | 0.05 | {0: 0.28, 1: 0.38, 42: 0.225} |
| small_amounts | B+D4: conformal router | 0.0 | -13.1 [-54.6, +15.3] | 0.76 | {0: -75.98925079345703, 1: 21.797001342773438, 42: 14.872998504638671} |
| small_amounts | B+D4: conformal router | 0.25 | +135.9 [+56.6, +288.3] | 0.00 | {0: 94.64699859619141, 1: 162.53574981689454, 42: 150.59674880981444} |
| small_amounts | B+D4: conformal router | 1.0 | +583.0 [+318.5, +1159.8] | 0.00 | {0: 606.555750427246, 1: 584.7520001220703, 42: 557.7680001831054} |
| small_amounts | B+D5: ensemble router | 0.0 | -49.5 [-68.8, -33.3] | 1.00 | {0: -64.53799911499023, 1: -45.80575057983398, 42: -38.27075134277344} |
| small_amounts | B+D5: ensemble router | 0.25 | -10.3 [-30.9, +5.6] | 0.84 | {0: -21.974249114990233, 1: -1.3182501220703124, 42: -7.563251342773437} |
| small_amounts | B+D5: ensemble router | 1.0 | +107.5 [+84.4, +128.1] | 0.00 | {0: 105.71700103759765, 1: 132.14425231933595, 42: 84.55924850463867} |
| small_amounts | B+D6: OOD router | 0.0 | -16.5 [-35.8, +0.2] | 0.97 | {0: -20.48425003051758, 1: -18.819248962402344, 42: -10.210249328613282} |
| small_amounts | B+D6: OOD router | 0.25 | +81.9 [+60.6, +102.5] | 0.00 | {0: 77.74199935913086, 1: 82.33949935913085, 42: 85.65599960327148} |
| small_amounts | B+D6: OOD router | 1.0 | +377.2 [+338.2, +413.4] | 0.00 | {0: 372.42074920654295, 1: 385.81574951171876, 42: 373.25475006103517} |
| small_amounts | B+D7: hardened model | 0.0 | -329.5 [-420.8, -256.7] | 1.00 | {0: -339.57, 1: -336.23, 42: -312.645} |
| small_amounts | B+D7: hardened model | 0.25 | -329.5 [-420.8, -256.7] | 1.00 | {0: -339.57, 1: -336.23, 42: -312.645} |
| small_amounts | B+D7: hardened model | 1.0 | -329.5 [-420.8, -256.7] | 1.00 | {0: -339.57, 1: -336.23, 42: -312.645} |
| small_amounts | B+D9: segment caps | 0.0 | +16.2 [-9.7, +49.7] | 0.12 | {0: 18.02, 1: 14.125, 42: 16.36} |
| small_amounts | B+D9: segment caps | 0.25 | +16.2 [-9.7, +49.7] | 0.12 | {0: 18.02, 1: 14.125, 42: 16.36} |
| small_amounts | B+D9: segment caps | 1.0 | +16.2 [-9.7, +49.7] | 0.12 | {0: 18.02, 1: 14.125, 42: 16.36} |
| small_amounts | DEPLOYED+D7 (hardened, own calibration) | 0.0 | -349.4 [-437.1, -279.5] | 1.00 | {0: -340.311750793457, 1: -382.39975059509277, 42: -325.3894998931885} |
| small_amounts | DEPLOYED+D7 (hardened, own calibration) | 0.25 | -225.9 [-310.2, -158.6] | 1.00 | {0: -222.36675048828124, 1: -242.8147508239746, 42: -212.39449966430664} |
| small_amounts | DEPLOYED+D7 (hardened, own calibration) | 1.0 | +144.7 [+52.0, +226.4] | 0.00 | {0: 131.46825317382812, 1: 175.9402520751953, 42: 126.59049911499024} |
| small_amounts | DEPLOYED, OOD escalates allows only | 0.0 | -53.0 [-80.2, -27.2] | 1.00 | {0: -61.713500061035155, 1: -53.13425048828125, 42: -44.0887483215332} |
| small_amounts | DEPLOYED, OOD escalates allows only | 0.25 | +72.6 [+39.8, +107.6] | 0.00 | {0: 62.65774765014648, 1: 80.08574905395508, 42: 75.1075016784668} |
| small_amounts | DEPLOYED, OOD escalates allows only | 1.0 | +449.4 [+384.3, +541.0] | 0.00 | {0: 435.77149871826174, 1: 479.7457516479492, 42: 432.69625213623044} |
| small_amounts | DEPLOYED: D2+D3+D6 | 0.0 | -53.3 [-80.3, -27.2] | 1.00 | {0: -62.09825012207031, 1: -53.37649993896484, 42: -44.383248748779295} |
| small_amounts | DEPLOYED: D2+D3+D6 | 0.25 | +72.4 [+39.8, +106.9] | 0.00 | {0: 62.37424743652344, 1: 79.90724960327148, 42: 74.89050109863281} |
| small_amounts | DEPLOYED: D2+D3+D6 | 1.0 | +449.4 [+384.3, +541.1] | 0.00 | {0: 435.791748046875, 1: 479.75850158691406, 42: 432.71175201416014} |
| small_amounts | S0: threshold 0.5 | 0.0 | +11.5 [-3.0, +24.4] | 0.06 | {0: 11.22, 1: 8.74, 42: 14.51} |
| small_amounts | S0: threshold 0.5 | 0.25 | +11.5 [-3.0, +24.4] | 0.06 | {0: 11.22, 1: 8.74, 42: 14.51} |
| small_amounts | S0: threshold 0.5 | 1.0 | +11.5 [-3.0, +24.4] | 0.06 | {0: 11.22, 1: 8.74, 42: 14.51} |

Bands chosen across validation resamples (share of replicates), per seed:

- seed 0: [0.0909, 0.9) 34%; [0.0091, 0.9) 10%; [0.0227, 0.9) 9%; [0.0091, 0.0909) 8%; [0.0455, 0.9) 7%; alpha chosen: {0.02: 0.95, 0.05: 0.05}
- seed 1: [0.0227, 0.9) 22%; [0.0909, 0.9) 14%; [0.0091, 0.9) 12%; [0.0455, 0.9) 10%; [0.0091, 0.0909) 9%; alpha chosen: {0.02: 0.9, 0.05: 0.1}
- seed 42: [0.0909, 0.9) 24%; [0.0091, 0.9) 22%; [0.0227, 0.9) 12%; [0.0909, 0.7273) 10%; [0.0091, 0.7273) 10%; alpha chosen: {0.02: 0.92, 0.05: 0.08}

