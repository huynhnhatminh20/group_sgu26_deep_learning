# Final Locked GENIA TEST Results (`protocol_clean_v1`)

- Generated: `2026-12-02T18:37:15+07:00`
- Locked `test.GENIA.json` SHA-256: `f103ea7c1120cac98149cf9d11f9b50ce3a66b52bcaf59c01902f41d445d24ac`

## 1. Per-Run TEST Exact-Match Micro Scores

| Run ID | Group | Family | Model | L | Precision (%) | Recall (%) | F1 (%) | T4 Throughput (sent/s) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `B0_convergence_seed42` | RQ1 | `B0_convergence` | `JuLayeredBiLSTMCRF` | — | 76.45 | 69.40 | **72.76** | — |
| `B0_convergence_seed43` | RQ1 | `B0_convergence` | `JuLayeredBiLSTMCRF` | — | 75.97 | 69.26 | **72.46** | — |
| `B0_convergence_seed44` | RQ1 | `B0_convergence` | `JuLayeredBiLSTMCRF` | — | 76.15 | 69.84 | **72.86** | — |
| `R0_seed42` | RQ1/RQ2 | `R0_Basic_L16` | `PyramidNestNER` | 16 | 77.76 | 76.15 | **76.94** | — |
| `R0_seed43` | RQ1/RQ2 | `R0_Basic_L16` | `PyramidNestNER` | 16 | 78.53 | 74.48 | **76.45** | 628.32 |
| `R0_seed44` | RQ1/RQ2 | `R0_Basic_L16` | `PyramidNestNER` | 16 | 78.03 | 74.61 | **76.28** | 595.82 |
| `R1_seed42` | RQ1/RQ2 | `R1_Full_L16` | `BiPyramidNestNER` | 16 | 78.24 | 72.66 | **75.35** | — |
| `R1_seed43` | RQ1/RQ2 | `R1_Full_L16` | `BiPyramidNestNER` | 16 | 78.78 | 74.30 | **76.48** | — |
| `R1_seed44` | RQ1/RQ2 | `R1_Full_L16` | `BiPyramidNestNER` | 16 | 77.60 | 75.35 | **76.46** | — |
| `O1_seed42` | RQ2 | `O1_Basic_L4` | `PyramidNestNER` | 4 | 78.93 | 73.51 | **76.12** | 1805.52 |
| `O1_seed43` | RQ2 | `O1_Basic_L4` | `PyramidNestNER` | 4 | 76.46 | 75.79 | **76.12** | 1837.96 |
| `O1_seed44` | RQ2 | `O1_Basic_L4` | `PyramidNestNER` | 4 | 78.44 | 73.24 | **75.75** | 1694.19 |
| `O2_seed42` | RQ2 | `O2_Basic_L8` | `PyramidNestNER` | 8 | 78.21 | 74.00 | **76.05** | 1086.88 |
| `O2_seed43` | RQ2 | `O2_Basic_L8` | `PyramidNestNER` | 8 | 78.84 | 73.69 | **76.17** | 1064.03 |
| `O2_seed44` | RQ2 | `O2_Basic_L8` | `PyramidNestNER` | 8 | 79.01 | 75.10 | **77.00** | 1079.44 |
| `O3_seed42` | RQ2 | `O3_Basic_L32` | `PyramidNestNER` | 32 | 77.84 | 75.35 | **76.58** | 386.84 |
| `O3_seed43` | RQ2 | `O3_Basic_L32` | `PyramidNestNER` | 32 | 77.42 | 75.21 | **76.30** | 399.06 |
| `O3_seed44` | RQ2 | `O3_Basic_L32` | `PyramidNestNER` | 32 | 77.39 | 75.08 | **76.22** | 384.28 |
| `Full_L4_noLM_seed42` | RQ2 | `Full_L4` | `BiPyramidNestNER` | 4 | 75.94 | 76.54 | **76.24** | 1751.29 |
| `Full_L4_noLM_seed43` | RQ2 | `Full_L4` | `BiPyramidNestNER` | 4 | 77.80 | 74.48 | **76.11** | 1775.10 |
| `Full_L4_noLM_seed44` | RQ2 | `Full_L4` | `BiPyramidNestNER` | 4 | 78.41 | 74.78 | **76.55** | 1607.70 |
| `Full_L8_noLM_seed42` | RQ2 | `Full_L8` | `BiPyramidNestNER` | 8 | 77.29 | 75.03 | **76.14** | 997.04 |
| `Full_L8_noLM_seed43` | RQ2 | `Full_L8` | `BiPyramidNestNER` | 8 | 77.95 | 74.61 | **76.24** | 1038.73 |
| `Full_L8_noLM_seed44` | RQ2 | `Full_L8` | `BiPyramidNestNER` | 8 | 77.57 | 75.03 | **76.28** | 1071.92 |
| `Full_L32_noLM_seed42` | RQ2 | `Full_L32` | `BiPyramidNestNER` | 32 | 77.77 | 75.72 | **76.73** | 313.46 |
| `Full_L32_noLM_seed43` | RQ2 | `Full_L32` | `BiPyramidNestNER` | 32 | 78.60 | 74.55 | **76.52** | 299.14 |
| `Full_L32_noLM_seed44` | RQ2 | `Full_L32` | `BiPyramidNestNER` | 32 | 77.45 | 74.73 | **76.06** | 277.73 |
| `H1_seed42` | RQ3 | `H1` | `PyramidNestNER` | 16 | 79.46 | 76.87 | **78.15** | — |
| `H2_seed42` | RQ3 | `H2` | `PyramidNestNER` | 16 | 79.91 | 75.63 | **77.71** | — |
| `H3_seed42` | RQ3 | `H3` | `PyramidNestNER` | 16 | 79.13 | 78.24 | **78.68** | — |
| `H4_seed42` | RQ3 | `H4` | `PyramidNestNER` | 16 | 79.24 | 76.94 | **78.08** | — |
| `H5_seed42` | RQ3 | `H5` | `PyramidNestNER` | 16 | 78.78 | 77.70 | **78.24** | — |
| `H6_seed42` | RQ3 | `H6` | `BiPyramidNestNER` | 16 | 80.14 | 76.89 | **78.48** | — |
| `A1_seed42` | RQ4 | `A1` | `PyramidNestNER` | 16 | 74.92 | 75.10 | **75.01** | — |
| `A2_seed42` | RQ4 | `A2` | `PyramidNestNER` | 16 | 77.90 | 75.28 | **76.57** | — |
| `A3_seed42` | RQ4 | `A3` | `PyramidNestNER` | 16 | 77.51 | 74.20 | **75.82** | — |
| `A4_seed42` | RQ4 | `A4` | `PyramidNestNER` | 16 | 79.73 | 73.15 | **76.30** | — |
| `A5_seed42` | RQ4 | `A5` | `PyramidNestNER` | 16 | 78.42 | 74.00 | **76.15** | — |
| `T1_seed42` | RQ4 | `T1` | `PyramidNestNER` | 16 | 76.62 | 75.62 | **76.11** | — |
| `T2_seed42` | RQ4 | `T2` | `PyramidNestNER` | 16 | 78.28 | 75.44 | **76.83** | — |

## 2. Grouped Mean ± Std Summary (Ready for LaTeX / Thesis Tables)

| Family | Group | N | Test P (%) | Test R (%) | Test F1 Mean ± Std (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `B0_convergence` | RQ1 | 3 | 76.19 | 69.50 | **72.69 ± 0.21** |
| `R0_Basic_L16` | RQ1/RQ2 | 3 | 78.11 | 75.08 | **76.56 ± 0.34** |
| `R1_Full_L16` | RQ1/RQ2 | 3 | 78.21 | 74.10 | **76.10 ± 0.65** |
| `O1_Basic_L4` | RQ2 | 3 | 77.94 | 74.18 | **76.00 ± 0.21** |
| `O2_Basic_L8` | RQ2 | 3 | 78.69 | 74.26 | **76.41 ± 0.52** |
| `O3_Basic_L32` | RQ2 | 3 | 77.55 | 75.21 | **76.37 ± 0.19** |
| `Full_L4` | RQ2 | 3 | 77.38 | 75.27 | **76.30 ± 0.23** |
| `Full_L8` | RQ2 | 3 | 77.60 | 74.89 | **76.22 ± 0.07** |
| `Full_L32` | RQ2 | 3 | 77.94 | 75.00 | **76.44 ± 0.34** |
| `H1` | RQ3 | 1 | 79.46 | 76.87 | **78.15** |
| `H2` | RQ3 | 1 | 79.91 | 75.63 | **77.71** |
| `H3` | RQ3 | 1 | 79.13 | 78.24 | **78.68** |
| `H4` | RQ3 | 1 | 79.24 | 76.94 | **78.08** |
| `H5` | RQ3 | 1 | 78.78 | 77.70 | **78.24** |
| `H6` | RQ3 | 1 | 80.14 | 76.89 | **78.48** |
| `A1` | RQ4 | 1 | 74.92 | 75.10 | **75.01** |
| `A2` | RQ4 | 1 | 77.90 | 75.28 | **76.57** |
| `A3` | RQ4 | 1 | 77.51 | 74.20 | **75.82** |
| `A4` | RQ4 | 1 | 79.73 | 73.15 | **76.30** |
| `A5` | RQ4 | 1 | 78.42 | 74.00 | **76.15** |
| `T1` | RQ4 | 1 | 76.62 | 75.62 | **76.11** |
| `T2` | RQ4 | 1 | 78.28 | 75.44 | **76.83** |
