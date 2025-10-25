# Invariant Similarity Metrics for Imaging
This repository contains exploratory code for comparing images under geometric transformations (eg: rotation).
The goal is to evaluate invariant similarity metrics on galaxy images.

`image_utils.py`: image generation and manipulation utilities.
`metrics.py`: similarity metrics and grid-search routines.
`run_ellipse.py`, `run_galaxy.py`, `run_portrait.py`: experiment scripts.

**Version 1**: Baseline implementation using rotation grid-search loops (to be optimized later).
