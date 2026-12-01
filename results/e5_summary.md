# E5 summary: held-out real bead PSFs (localize-psf widefield, NA 1.3)

725 isolated beads detected, 647 kept by QC (second-source / flux-outlier rejection, not shape); 200 held out. Metric: mean relative L2 residual of the z0 PSF after optimal amplitude/offset/sub-pixel-shift alignment (lower is better).

Measured focus field (best-focus plane index): 4.77 + -0.247 x + 0.751 y + 0.639 r²; residual 0.046 planes = 11 nm (x, y in [-1, 1] over the 133 µm FOV).

Shot-noise floor (Poisson, gain 1 ADU/photon; indicative): ≈ 0.033

| method                                                  | 8               | 16              | 32              | 64              | 128             | 447             |
|:--------------------------------------------------------|:----------------|:----------------|:----------------|:----------------|:----------------|:----------------|
| mean (invariant)                                        | 0.1517 ± 0.0067 | 0.1093 ± 0.0018 | 0.1128 ± 0.0048 | 0.1149 ± 0.0054 | 0.1101 ± 0.0019 | 0.1098 ± 0.0000 |
| nearest bead                                            | 0.2049 ± 0.0335 | 0.1042 ± 0.0019 | 0.1200 ± 0.0296 | 0.1376 ± 0.0217 | 0.1204 ± 0.0131 | 0.1175 ± 0.0000 |
| IDW kNN                                                 | 0.1492 ± 0.0206 | 0.0957 ± 0.0011 | 0.1010 ± 0.0167 | 0.1073 ± 0.0081 | 0.0961 ± 0.0081 | 0.0959 ± 0.0000 |
| poly pixels (PSFEx)                                     | 0.1956 ± 0.0108 | 0.0939 ± 0.0033 | 0.1114 ± 0.0255 | 0.1017 ± 0.0064 | 0.0837 ± 0.0056 | 0.0775 ± 0.0000 |
| PCA+poly (Jee07)                                        | 0.1958 ± 0.0105 | 0.0924 ± 0.0028 | 0.1094 ± 0.0248 | 0.1029 ± 0.0076 | 0.0840 ± 0.0058 | 0.0796 ± 0.0000 |
| PCA+RBF (Gentile13)                                     | 0.2071 ± 0.0602 | 0.0905 ± 0.0031 | 0.0947 ± 0.0111 | 0.0980 ± 0.0060 | 0.0840 ± 0.0053 | 0.0800 ± 0.0000 |
| PCA+GP (PIFF-like)                                      | 0.1531 ± 0.0080 | 0.1016 ± 0.0074 | 0.1023 ± 0.0082 | 0.1038 ± 0.0113 | 0.0862 ± 0.0050 | 0.0810 ± 0.0000 |
| physics: Zernike field (quadratic) + const higher modes | 0.1847 ± 0.0858 | 0.0838 ± 0.0014 | 0.0973 ± 0.0255 | 0.0979 ± 0.0253 | 0.0824 ± 0.0003 | nan             |
| hybrid: physics + GP residual                           | 0.2127 ± 0.0846 | 0.0797 ± 0.0009 | 0.0872 ± 0.0089 | 0.0855 ± 0.0046 | 0.0792 ± 0.0023 | nan             |
