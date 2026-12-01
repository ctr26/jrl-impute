# E3 summary: blind spatially varying deconvolution (decentred:1 field, 96² cells3d crop, 2000 peak photons, bg 2)

| method                                        |    psnr |   ssim |   psf_rel_l2 |   seconds |
|:----------------------------------------------|--------:|-------:|-------------:|----------:|
| oracle field (3 planes)                       | 33.0877 | 0.9037 |       0      |   59.1308 |
| diffraction-limited PSF (3 planes)            | 31.263  | 0.8987 |       0.3147 |   59.0361 |
| bead-calibrated Zquad-31 (32 beads, 3 planes) | 32.7664 | 0.9018 |       0.0514 |   69.0876 |
| BLIND Seidel-5, 3 planes (diversity)          | 32.6921 | 0.9015 |       0.0709 |  141.404  |
| BLIND Seidel-5, in-focus only                 | 29.1047 | 0.8333 |       0.3147 |   36.5833 |
| BLIND Zquad-31, 3 planes (diversity)          | 32.8974 | 0.9025 |       0.0577 |  172.019  |
| BLIND Zquad-31, in-focus only                 | 29.1047 | 0.8333 |       0.3147 |   33.1147 |
