# v5.1 Phase 4 — Blind N=805 + 60 OOD 2D Semantic Manifold Audit

- **Selected Projector:** `P1_NYSTROM_COSINE_MDS` (`SHA-256: 69f6ee31d9b1241e...`, `Zero-Torch: True`)

| Method | T(10) ↑ | C(10) ↑ | Shepard ρ ↑ | 2D Sil ↑ | OOD Sep ↑ | OOD Clump ↓ | N=500 p50 (ms) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P0_LINEAR_PCA | 0.7430 | 0.8825 | 0.4344 | -0.0167 | 0.6042 | 0.0000 | 50.80 |
| **P1_NYSTROM_COSINE_MDS** | 0.7800 | 0.8846 | 0.5568 | -0.0389 | 0.5067 | 0.0667 | 69.08 |
| P2_RBF_KERNEL_PCA | 0.7829 | 0.8926 | 0.5187 | 0.0058 | 0.4822 | 0.0000 | 59.44 |

**Gates Passed:** `3/7` — `{'T10_ge_080': False, 'C10_ge_080': True, 'shepard_ge_055': True, 'ood_sep_gt_115': False, 'ood_clump_le_005': False, 'n500_latency_le_40ms': False, 'zero_torch_loaded': True}`
