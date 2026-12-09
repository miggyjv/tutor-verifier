# Ablations

Every row ends in the same controller head. Brackets: 95% bootstrap intervals over problems. 'vs one 27B call': turns only this config got right v turns only the single raw-text 27B call got right, exact McNemar p.

| config | set | correct action | wrong corrections | clarify | missed | cost / turn | vs one 27B call (p) |
|---|---|---|---|---|---|---|---|
| LLM only | mr_test (400) | 81.5% [78, 85] | 10.5% | 0.0% | 8.0% | $0.00027 | 11 v 44 (8.7e-06) |
| LLM only | pb_held (180) | 83.9% [79, 89] | 12.8% | 0.6% | 2.8% | $0.00039 | 5 v 14 (0.0636) |
| LLM only | test (362) | 72.9% [68, 78] | 19.9% | 0.0% | 7.2% | $0.00026 | 10 v 37 (9.85e-05) |
| LLM + fidelity verifier | mr_test (400) | 87.5% [84, 91] | 11.8% | 0.0% | 0.8% | $0.00049 | 9 v 18 (0.122) |
| LLM + fidelity verifier | pb_held (180) | 84.4% [79, 89] | 12.2% | 0.6% | 2.8% | $0.00044 | 5 v 13 (0.0963) |
| LLM + fidelity verifier | test (362) | 78.2% [73, 83] | 21.8% | 0.0% | 0.0% | $0.00045 | 13 v 21 (0.229) |
| LLM + math verifier | mr_test (400) | 78.8% [75, 83] | 8.0% | 5.8% | 7.5% | $0.00046 | 8 v 52 (5.21e-09) |
| LLM + math verifier | pb_held (180) | 81.1% [75, 87] | 12.2% | 4.4% | 2.2% | $0.00059 | 4 v 18 (0.00434) |
| LLM + math verifier | test (362) | 70.4% [66, 75] | 17.4% | 6.3% | 5.8% | $0.00047 | 8 v 44 (4.04e-07) |
| Full pipeline | mr_test (400) | 85.8% [82, 89] | 9.5% | 4.2% | 0.5% | $0.00061 | 8 v 24 (0.007) |
| Full pipeline | pb_held (180) | 81.7% [76, 87] | 11.7% | 4.4% | 2.2% | $0.00062 | 4 v 17 (0.0072) |
| Full pipeline | test (362) | 76.5% [72, 81] | 20.4% | 3.0% | 0.0% | $0.00061 | 9 v 23 (0.0201) |
| LLM, quoted spans only | mr_test (400) | 87.5% [84, 91] | 11.8% | 0.0% | 0.8% | $0.00027 | 9 v 18 (0.122) |
| LLM, quoted spans only | pb_held (180) | 84.4% [79, 89] | 12.2% | 0.6% | 2.8% | $0.00039 | 5 v 13 (0.0963) |
| LLM, quoted spans only | test (362) | 78.2% [73, 83] | 21.8% | 0.0% | 0.0% | $0.00026 | 13 v 21 (0.229) |
| Math verifier, quoted spans only (deployed default) | mr_test (400) | 85.8% [82, 89] | 9.5% | 4.2% | 0.5% | $0.00040 | 8 v 24 (0.007) |
| Math verifier, quoted spans only (deployed default) | pb_held (180) | 81.7% [76, 87] | 11.7% | 4.4% | 2.2% | $0.00057 | 4 v 17 (0.0072) |
| Math verifier, quoted spans only (deployed default) | test (362) | 76.5% [72, 81] | 20.4% | 3.0% | 0.0% | $0.00043 | 9 v 23 (0.0201) |
| One 27B call, raw text | calibrate (409) | 79.7% [74, 85] | 18.8% | 1.0% | 0.5% | $0.00020 |  |
| One 27B call, raw text | mr_reserve (593) | 87.4% [85, 90] | 11.0% | 0.2% | 1.5% | $0.00015 |  |
| One 27B call, raw text | mr_test (400) | 89.8% [87, 93] | 9.0% | 0.0% | 1.2% | $0.00018 |  |
| One 27B call, raw text | pb_dev (191) | 88.5% [83, 93] | 11.0% | 0.0% | 0.5% | $0.00021 |  |
| One 27B call, raw text | pb_held (180) | 88.9% [84, 93] | 6.7% | 0.6% | 3.9% | $0.00021 |  |
| One 27B call, raw text | test (362) | 80.4% [76, 85] | 19.6% | 0.0% | 0.0% | $0.00019 |  |
| One Opus call, raw text | mr_test (400) | 92.0% [89, 95] | 7.5% | 0.0% | 0.5% | $0.00534 | 16 v 7 (0.0931) |
| One Opus call, raw text | pb_held (180) | 92.2% [88, 96] | 5.0% | 0.0% | 2.8% | $0.00660 | 9 v 3 (0.146) |
| One Opus call, raw text | test (362) | 79.0% [74, 83] | 21.0% | 0.0% | 0.0% | $0.00586 | 15 v 20 (0.5) |
| v2 segmentation: fine 9B steps (LLM, quotes) | calibrate (409) | 79.7% [74, 85] | 19.3% | 0.0% | 1.0% | $0.00028 | 10 v 10 (1) |
| v2 segmentation: fine 9B steps (LLM, quotes) | mr_test (400) | 90.5% [88, 93] | 8.5% | 0.0% | 1.0% | $0.00026 | 10 v 7 (0.629) |
| v2 segmentation: fine 9B steps (LLM, quotes) | pb_dev (191) | 93.7% [90, 97] | 6.3% | 0.0% | 0.0% | $0.00043 | 12 v 2 (0.0129) |
| v2 segmentation: fine 9B steps (LLM, quotes) | pb_held (180) | 90.0% [85, 94] | 7.8% | 0.0% | 2.2% | $0.00041 | 7 v 5 (0.774) |
| v2 segmentation: fine 9B steps (LLM, quotes) | test (362) | 79.3% [75, 84] | 20.7% | 0.0% | 0.0% | $0.00027 | 12 v 16 (0.572) |
| v2 segmentation: sentences (LLM, quotes) | calibrate (409) | 79.0% [73, 84] | 20.1% | 0.0% | 1.0% | $0.00021 | 9 v 12 (0.664) |
| v2 segmentation: sentences (LLM, quotes) | mr_test (400) | 90.2% [87, 93] | 8.8% | 0.0% | 1.0% | $0.00018 | 10 v 8 (0.815) |
| v2 segmentation: sentences (LLM, quotes) | pb_dev (191) | 92.2% [88, 96] | 7.8% | 0.0% | 0.0% | $0.00030 | 11 v 4 (0.118) |
| v2 segmentation: sentences (LLM, quotes) | pb_held (180) | 88.3% [83, 93] | 9.4% | 0.0% | 2.2% | $0.00026 | 5 v 6 (1) |
| v2 segmentation: sentences (LLM, quotes) | test (362) | 79.3% [75, 84] | 20.7% | 0.0% | 0.0% | $0.00019 | 11 v 15 (0.557) |
| v2 LLM, quoted spans only | calibrate (409) | 79.7% [74, 85] | 19.3% | 0.0% | 1.0% | $0.00028 | 10 v 10 (1) |
| v2 LLM, quoted spans only | mr_test (400) | 90.5% [88, 93] | 8.5% | 0.0% | 1.0% | $0.00026 | 10 v 7 (0.629) |
| v2 LLM, quoted spans only | pb_dev (191) | 93.7% [90, 97] | 6.3% | 0.0% | 0.0% | $0.00043 | 12 v 2 (0.0129) |
| v2 LLM, quoted spans only | pb_held (180) | 90.0% [85, 94] | 7.8% | 0.0% | 2.2% | $0.00041 | 7 v 5 (0.774) |
| v2 LLM, quoted spans only | test (362) | 79.3% [75, 84] | 20.7% | 0.0% | 0.0% | $0.00027 | 12 v 16 (0.572) |
| v2 math verifier, quoted spans only | calibrate (409) | 79.5% [74, 84] | 18.1% | 2.2% | 0.2% | $0.00049 | 9 v 10 (1) |
| v2 math verifier, quoted spans only | mr_reserve (593) | 85.8% [83, 89] | 10.5% | 3.4% | 0.3% | $0.00039 | 15 v 24 (0.2) |
| v2 math verifier, quoted spans only | mr_test (400) | 88.2% [85, 92] | 8.2% | 3.0% | 0.5% | $0.00040 | 7 v 13 (0.263) |
| v2 math verifier, quoted spans only | pb_dev (191) | 91.6% [88, 95] | 4.2% | 4.2% | 0.0% | $0.00065 | 11 v 5 (0.21) |
| v2 math verifier, quoted spans only | pb_held (180) | 88.3% [83, 93] | 6.7% | 2.2% | 2.8% | $0.00066 | 5 v 6 (1) |
| v2 math verifier, quoted spans only | test (362) | 77.6% [73, 82] | 16.3% | 6.1% | 0.0% | $0.00047 | 9 v 19 (0.0872) |
| v2 LLM only (27B rewrites trusted) | calibrate (409) | 80.0% [74, 85] | 19.1% | 0.0% | 1.0% | $0.00070 | 11 v 10 (1) |
| v2 LLM only (27B rewrites trusted) | mr_test (400) | 90.5% [88, 93] | 8.5% | 0.0% | 1.0% | $0.00074 | 10 v 7 (0.629) |
| v2 LLM only (27B rewrites trusted) | pb_dev (191) | 93.7% [90, 97] | 6.3% | 0.0% | 0.0% | $0.00147 | 12 v 2 (0.0129) |
| v2 LLM only (27B rewrites trusted) | pb_held (180) | 89.4% [85, 94] | 8.3% | 0.0% | 2.2% | $0.00133 | 7 v 6 (1) |
| v2 LLM only (27B rewrites trusted) | test (362) | 79.3% [75, 84] | 20.7% | 0.0% | 0.0% | $0.00070 | 12 v 16 (0.572) |
| v2 LLM + fidelity verifier | calibrate (409) | 80.0% [74, 85] | 19.1% | 0.0% | 1.0% | $0.00078 | 11 v 10 (1) |
| v2 LLM + fidelity verifier | mr_test (400) | 90.5% [88, 93] | 8.5% | 0.0% | 1.0% | $0.00074 | 10 v 7 (0.629) |
| v2 LLM + fidelity verifier | pb_dev (191) | 93.7% [90, 97] | 6.3% | 0.0% | 0.0% | $0.00153 | 12 v 2 (0.0129) |
| v2 LLM + fidelity verifier | pb_held (180) | 90.0% [85, 94] | 7.8% | 0.0% | 2.2% | $0.00140 | 7 v 5 (0.774) |
| v2 LLM + fidelity verifier | test (362) | 79.3% [75, 84] | 20.7% | 0.0% | 0.0% | $0.00078 | 12 v 16 (0.572) |
| v2 LLM + math verifier | calibrate (409) | 79.7% [75, 85] | 17.8% | 2.2% | 0.2% | $0.00091 | 10 v 10 (1) |
| v2 LLM + math verifier | mr_test (400) | 88.2% [85, 92] | 8.2% | 3.0% | 0.5% | $0.00088 | 7 v 13 (0.263) |
| v2 LLM + math verifier | pb_dev (191) | 91.6% [88, 95] | 4.2% | 4.2% | 0.0% | $0.00169 | 11 v 5 (0.21) |
| v2 LLM + math verifier | pb_held (180) | 86.7% [82, 91] | 7.8% | 2.8% | 2.8% | $0.00160 | 5 v 9 (0.424) |
| v2 LLM + math verifier | test (362) | 77.6% [73, 82] | 16.6% | 5.8% | 0.0% | $0.00087 | 9 v 19 (0.0872) |
| v2 full pipeline | calibrate (409) | 79.7% [75, 85] | 17.8% | 2.2% | 0.2% | $0.00098 | 10 v 10 (1) |
| v2 full pipeline | mr_reserve (593) | 85.8% [83, 89] | 10.5% | 3.4% | 0.3% | $0.00083 | 15 v 24 (0.2) |
| v2 full pipeline | mr_test (400) | 88.2% [85, 92] | 8.2% | 3.0% | 0.5% | $0.00088 | 7 v 13 (0.263) |
| v2 full pipeline | pb_dev (191) | 91.6% [88, 95] | 4.2% | 4.2% | 0.0% | $0.00175 | 11 v 5 (0.21) |
| v2 full pipeline | pb_held (180) | 87.8% [83, 93] | 7.2% | 2.2% | 2.8% | $0.00166 | 5 v 7 (0.774) |
| v2 full pipeline | test (362) | 77.6% [73, 82] | 16.6% | 5.8% | 0.0% | $0.00096 | 9 v 19 (0.0872) |
| v2 LLM, quoted spans + ensemble | calibrate (409) | 79.5% [74, 85] | 18.3% | 1.7% | 0.5% | $0.00050 | 3 v 4 (1) |
| v2 LLM, quoted spans + ensemble | mr_test (400) | 90.0% [87, 93] | 8.5% | 0.5% | 1.0% | $0.00046 | 3 v 2 (1) |
| v2 LLM, quoted spans + ensemble | pb_dev (191) | 90.0% [85, 94] | 7.8% | 2.1% | 0.0% | $0.00067 | 3 v 0 (0.25) |
| v2 LLM, quoted spans + ensemble | pb_held (180) | 88.9% [84, 93] | 6.7% | 1.1% | 3.3% | $0.00064 | 2 v 2 (1) |
| v2 LLM, quoted spans + ensemble | test (362) | 79.8% [75, 84] | 18.8% | 1.4% | 0.0% | $0.00048 | 3 v 5 (0.727) |
| v2 LLM + fidelity verifier + ensemble | calibrate (409) | 79.7% [74, 85] | 18.1% | 1.7% | 0.5% | $0.00100 | 4 v 4 (1) |
| v2 LLM + fidelity verifier + ensemble | mr_test (400) | 90.0% [87, 93] | 8.5% | 0.5% | 1.0% | $0.00094 | 3 v 2 (1) |
| v2 LLM + fidelity verifier + ensemble | pb_dev (191) | 90.0% [85, 94] | 7.8% | 2.1% | 0.0% | $0.00177 | 3 v 0 (0.25) |
| v2 LLM + fidelity verifier + ensemble | pb_held (180) | 88.9% [84, 93] | 6.7% | 1.1% | 3.3% | $0.00163 | 2 v 2 (1) |
| v2 LLM + fidelity verifier + ensemble | test (362) | 79.8% [75, 84] | 18.8% | 1.4% | 0.0% | $0.00100 | 3 v 5 (0.727) |
| v2 full pipeline + ensemble | calibrate (409) | 80.0% [74, 85] | 18.1% | 1.7% | 0.2% | $0.00121 | 4 v 3 (1) |
| v2 full pipeline + ensemble | mr_reserve (593) | 87.2% [85, 90] | 10.8% | 1.2% | 0.8% | $0.00100 | 7 v 8 (1) |
| v2 full pipeline + ensemble | mr_test (400) | 89.8% [87, 93] | 8.8% | 0.8% | 0.8% | $0.00108 | 2 v 2 (1) |
| v2 full pipeline + ensemble | pb_dev (191) | 89.0% [84, 93] | 8.4% | 2.6% | 0.0% | $0.00200 | 2 v 1 (1) |
| v2 full pipeline + ensemble | pb_held (180) | 87.2% [82, 92] | 6.1% | 3.3% | 3.3% | $0.00189 | 1 v 4 (0.375) |
| v2 full pipeline + ensemble | test (362) | 79.8% [75, 84] | 17.7% | 2.5% | 0.0% | $0.00118 | 3 v 5 (0.727) |

v2 segmentation chosen on the dev splits: **fine** (correct action fine 84.2%, sentences 83.2%).

**Not run or no rows:** LLM only (calibrate), LLM + fidelity verifier (calibrate), LLM + math verifier (calibrate), Full pipeline (calibrate), LLM, quoted spans only (calibrate), Math verifier, quoted spans only (deployed default) (calibrate), One Opus call, raw text (calibrate), LLM only (mr_reserve), LLM + fidelity verifier (mr_reserve), LLM + math verifier (mr_reserve), Full pipeline (mr_reserve), LLM, quoted spans only (mr_reserve), Math verifier, quoted spans only (deployed default) (mr_reserve), One Opus call, raw text (mr_reserve), v2 segmentation: fine 9B steps (LLM, quotes) (mr_reserve), v2 segmentation: sentences (LLM, quotes) (mr_reserve), v2 LLM, quoted spans only (mr_reserve), v2 LLM only (27B rewrites trusted) (mr_reserve), v2 LLM + fidelity verifier (mr_reserve), v2 LLM + math verifier (mr_reserve), v2 LLM, quoted spans + ensemble (mr_reserve), v2 LLM + fidelity verifier + ensemble (mr_reserve), LLM only (pb_dev), LLM + fidelity verifier (pb_dev), LLM + math verifier (pb_dev), Full pipeline (pb_dev), LLM, quoted spans only (pb_dev), Math verifier, quoted spans only (deployed default) (pb_dev), One Opus call, raw text (pb_dev)
