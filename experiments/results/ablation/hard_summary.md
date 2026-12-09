# Hard mode: competition problems (ProcessBench MATH, OlympiadBench, Omni-MATH)

Answer keys are each problem's official worked solution from its source dataset. Final answers are compared symbolically, the number check is off, and the fidelity verifier (trained on grade-school rewrites) is outside its training distribution. 'vs one 27B call': exact McNemar on paired turns.

| config | set | correct action | wrong corrections | clarify | missed | cost / turn | vs one 27B call (p) |
|---|---|---|---|---|---|---|---|
| Math verifier, quoted spans only (deployed default) | hard_math (300) | 76.7% [72, 82] | 11.0% | 11.7% | 0.7% | $0.00105 | 21 v 29 (0.322) |
| Math verifier, quoted spans only (deployed default) | hard_olympiad (300) | 67.0% [61, 73] | 17.3% | 15.3% | 0.3% | $0.00169 | 16 v 47 (0.000117) |
| Math verifier, quoted spans only (deployed default) | hard_omni (269) | 63.6% [58, 69] | 17.8% | 17.1% | 1.5% | $0.00163 | 22 v 41 (0.0226) |
| One 27B call, raw text | hard_math (300) | 79.3% [75, 84] | 13.3% | 2.3% | 5.0% | $0.00026 |  |
| One 27B call, raw text | hard_olympiad (300) | 77.3% [73, 82] | 15.7% | 5.0% | 2.0% | $0.00034 |  |
| One 27B call, raw text | hard_omni (269) | 70.6% [65, 76] | 19.3% | 5.6% | 4.5% | $0.00031 |  |
| One Opus call, raw text | hard_math (300) | 88.7% [85, 92] | 10.3% | 0.0% | 1.0% | $0.01022 | 42 v 14 (0.000234) |
| One Opus call, raw text | hard_olympiad (300) | 82.3% [78, 87] | 16.7% | 0.3% | 0.7% | $0.01486 | 41 v 26 (0.0864) |
| One Opus call, raw text | hard_omni (269) | 80.7% [76, 86] | 17.5% | 0.7% | 1.1% | $0.01430 | 48 v 21 (0.00155) |
| v2 LLM, quoted spans only | hard_math (300) | 84.7% [80, 89] | 14.7% | 0.0% | 0.7% | $0.00055 | 32 v 16 (0.0293) |
| v2 LLM, quoted spans only | hard_olympiad (300) | 76.0% [71, 81] | 23.3% | 0.0% | 0.7% | $0.00082 | 31 v 35 (0.712) |
| v2 LLM, quoted spans only | hard_omni (269) | 75.8% [71, 81] | 22.7% | 0.0% | 1.5% | $0.00077 | 35 v 21 (0.0814) |
| v2 math verifier, quoted spans only | hard_math (300) | 80.3% [76, 85] | 8.3% | 10.3% | 1.0% | $0.00111 | 24 v 21 (0.766) |
| v2 math verifier, quoted spans only | hard_olympiad (300) | 68.7% [63, 74] | 14.0% | 17.3% | 0.0% | $0.00188 | 24 v 50 (0.00337) |
| v2 math verifier, quoted spans only | hard_omni (269) | 67.3% [62, 73] | 14.1% | 16.7% | 1.9% | $0.00176 | 29 v 38 (0.328) |
| v2 LLM + fidelity verifier | hard_math (300) | 84.7% [80, 89] | 14.7% | 0.0% | 0.7% | $0.00228 | 32 v 16 (0.0293) |
| v2 LLM + fidelity verifier | hard_olympiad (300) | 76.3% [71, 81] | 23.0% | 0.0% | 0.7% | $0.00321 | 32 v 35 (0.807) |
| v2 LLM + fidelity verifier | hard_omni (269) | 76.6% [71, 82] | 21.9% | 0.0% | 1.5% | $0.00300 | 36 v 20 (0.044) |
| v2 full pipeline | hard_math (300) | 80.7% [76, 85] | 8.3% | 10.3% | 0.7% | $0.00284 | 25 v 21 (0.659) |
| v2 full pipeline | hard_olympiad (300) | 68.7% [63, 74] | 14.3% | 17.0% | 0.0% | $0.00428 | 24 v 50 (0.00337) |
| v2 full pipeline | hard_omni (269) | 67.7% [62, 73] | 13.4% | 17.1% | 1.9% | $0.00402 | 30 v 38 (0.396) |
| v2 LLM, quoted spans + ensemble | hard_math (300) | 80.0% [75, 84] | 10.3% | 6.0% | 3.7% | $0.00088 | 9 v 7 (0.804) |
| v2 LLM, quoted spans + ensemble | hard_olympiad (300) | 75.3% [70, 80] | 12.7% | 10.3% | 1.7% | $0.00128 | 9 v 15 (0.307) |
| v2 LLM, quoted spans + ensemble | hard_omni (269) | 68.8% [63, 74] | 12.3% | 15.2% | 3.7% | $0.00120 | 7 v 12 (0.359) |
| v2 full pipeline + ensemble | hard_math (300) | 79.3% [75, 84] | 9.7% | 7.3% | 3.7% | $0.00318 | 7 v 7 (1) |
| v2 full pipeline + ensemble | hard_olympiad (300) | 73.7% [68, 79] | 10.3% | 14.3% | 1.7% | $0.00475 | 6 v 17 (0.0347) |
| v2 full pipeline + ensemble | hard_omni (269) | 66.2% [60, 72] | 10.0% | 20.1% | 3.7% | $0.00448 | 5 v 17 (0.0169) |
