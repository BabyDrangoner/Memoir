IR2R navigation performance with persistent memory and retrieval

| Methods | Val Seen TL ↓ | Val Seen NE ↓ | Val Seen nDTW ↑ | Val Seen SR ↑ | Val Seen SPL ↑ | Val Seen t-nDTW ↑ | Val Unseen TL ↓ | Val Unseen NE ↓ | Val Unseen nDTW ↑ | Val Unseen SR ↑ | Val Unseen SPL ↑ | Val Unseen t-nDTW ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Memoir (GR-DUET) | 11.8 ± 0.4 | 3.0 ± 0.0 | 74.1 ± 0.3 | 72.2 ± 0.2 | 66.7 ± 0.5 | 61.9 ± 0.3 | 10.2 ± 0.2 | 2.5 ± 0.0 | 79.2 ± 0.2 | 77.6 ± 0.5 | 73.3 ± 0.1 | 66.9 ± 0.7 |
| Memoir + Mamba-2 (2 × 512) | **11.45** | 3.51 | 71.97 | 67.85 | 62.83 | 60.24 | 10.46 | 2.72 | 77.64 | 75.18 | 70.68 | 65.06 |
| Memoir + Mamba-2 (4 × 768) | 11.83 | 3.20 | 72.93 | 69.54 | 64.47 | 60.04 | 10.72 | 2.70 | 77.27 | 75.73 | 70.54 | 63.35 |
| Memoir + Hybrid<br>(3 Mamba-2 + 1 Attention, 768) | 12.33 | 3.27 | 71.96 | 70.43 | 64.24 | 58.50 | 11.28 | 2.66 | 76.63 | 75.56 | 70.03 | 61.91 |
| Memoir + Hybrid<br>(pretrain-only WM, author policy) | 12.16 | **2.93** | 74.09 | **73.10** | **66.86** | 62.05 | **10.27** | 2.61 | 78.44 | 76.97 | 72.56 | 65.56 |
| Memoir + Loop (R = 2)<br>(pretrain-only WM, author policy) | 12.14 | 2.93 | **74.12** | 72.90 | 66.69 | **62.05** | 10.32 | **2.53** | **78.82** | **77.74** | **73.20** | **66.01** |

Paper: GR-DUET + Memoir, Table II of Memoir v2 (three runs; original precision and ± values).

Bold marks the best unrounded value among our five experiments in each column. TL and NE are in meters; all other metrics use a 0–100 scale.

Our evaluations use seed 0 and batch 4 on 1,011 seen and 2,349 unseen instructions. Retrieval cap P = 20 for Mamba-2 (2 × 512) and 10 for all other rows.

Post-trained checkpoints: 15,001 (2 × 512), 10,103 (4 × 768) and 5,079 (Hybrid). The 2 × 512 and Hybrid used train_fit; the 4 × 768 used full training tours.

The last two rows use the author’s IR2R policy and encoders with H = 5. Hybrid uses the final pretraining checkpoint (5,000); Loop uses step 3,000, selected by val_unseen SR across five checkpoints.

Hybrid uses three Mamba-2 layers and one causal attention layer at width 768. Loop applies the shared attention layer twice (R = 2).
