# Multiphase Particle-Based Simulation of Poro-Elasto-Capillary Effects

[![Paper](https://img.shields.io/badge/Paper-DOI-blue)](https://doi.org/10.1145/3757377.3763960) 
[![Taichi](https://img.shields.io/badge/Made%20with-Taichi-orange?logo=python&logoColor=white)](https://www.taichi-lang.org/)

This repository will host the official source code for our paper: **"Multiphase Particle-Based Simulation of Poro-Elasto-Capillary Effects"**.

<p align="center">
  <img src="cracker.gif" alt="Teaser GIF" width="80%">
  <br>
  <em>(Fracture behavior of a cracker after softening induced by immersion into coffee.)</em>
</p>

## Acknowledgements

Our implementation builds upon the excellent foundation of the **TiSPH_multiphase** project. We are deeply grateful to its authors for their high-quality open-source contribution, which greatly facilitated our research.

*   **Original Repository:** [sakamotoyan/TiSPH_multiphase](https://github.com/sakamotoyan/TiSPH_multiphase.git)

## Platform

This software is developed using the [Taichi Programming Language](https://www.taichi-lang.org/), making it cross-platform. It has been thoroughly tested on **Ubuntu 20.04** and **Windows 10/11**.

## Requirements & Installation

For maximum compatibility and to ensure reproducibility, we strongly recommend setting up an environment with the exact package versions used for development and testing.

*   **Python:** `3.9`
*   **Taichi:** `1.6.0`
*   **Numpy:** Essential for data generation.
*   **Matplotlib:** Used for visualizing and plotting results.
*   **OpenGL or Vulkan:** Necessary for the GUI-based 3D demos.

## Running the Demos
This repository includes several scenes to reproduce the key results from our paper. All runnable demo scripts are located in the `scenes/` directory and their filenames are prefixed with `scenes_`.