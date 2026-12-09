# Wave Shoaling and Run-Up Simulation (`PyMPDATA`)

Numerical modeling of gravity wave propagation over variable bathymetry and run-up onto a dry beach using the **Shallow Water Equations** implemented in **PyMPDATA**. The repository includes simulation scripts, parameter sensitivity studies, and 3D animations.

## Physical & Numerical Scope

* **Physical model:** 1D shallow water equations over variable bed elevation $b(x)$ with shoreward initial velocity coupling ($u = -\sqrt{g/h_0}\,\eta$), on a planar beach with dry land above the still-water level; run-up is measured as the elevation of the wet front.
* **Scaling analysis:** Investigation of initial impulse amplitude ($A$), offshore undisturbed depth ($h_0 = -b_{\text{end}}$), and beach slope ($\alpha$) on wave amplification and run-up, compared against Synolakis scaling trends.
* **Impulse vs. soliton behavior:** The initial Gaussian impulse has its width tied to the solitary wave scaling, $\sigma = \sqrt{2h_0^3/(3A)}$, so that wavelength scales with depth and amplitude as assumed by Synolakis theory; a fixed-width impulse gives wrong trends with depth and slope.
* **Wetting-drying stability:** Thin water layers near the shoreline are handled by a desingularized velocity, $u = h\,uh/(h^2 + \varepsilon^2)$ (`eps`), which stays bounded as $h \to 0$ and keeps $|C| \le 1$ without clipping; $C_{\text{target}}$ controls the time step, and boundary faces take the velocity of the nearest cell (open boundaries).
* **Reproducible report:** A GitHub Actions workflow renders the notebook with Quarto into a 2-page PDF and uploads the animations as a separate artifact.

## Repository Contents

* **Simulation & analysis scripts** — single-case runs and parametric sweeps across amplitude, depth, and slope.
* **Visualizations & animations** — 3D and cross-section animations of the water surface above the bathymetry (`matplotlib`, `FuncAnimation`).

## Stack

* Python, `numpy`, `matplotlib`, `PyMPDATA`