# Wave Shoaling and Run-Up Simulation (`PyMPDATA`)

Numerical modeling of gravity wave propagation over variable bathymetry and run-up onto a dry beach using the **Shallow Water Equations** implemented in **PyMPDATA**. The repository includes simulation scripts, parameter sensitivity studies, and 3D animations.

## Physical & Numerical Scope

* **Physical model:** 1D shallow water equations over variable bed elevation $b(x)$ with shoreward initial velocity coupling ($u = -\sqrt{g/h_0}\,\eta$).
* **Scaling analysis:** Investigation of initial impulse amplitude ($A$), offshore undisturbed depth ($h_0 = -b_{\text{end}}$), and beach slope ($\alpha$) on wave amplification and run-up, compared against Synolakis scaling trends.
* **Impulse vs. soliton behavior:** Comparison between a fixed-width ($\sigma$) initial Gaussian impulse and solitary wave theory where wavelength/width scales with depth.
* **Wetting-drying stability:** Handling thin water layers near the shoreline via a wet-cell threshold (`eps`), $C_{\text{target}}$ time-step control, and Courant-number clipping (`np.clip`) on the wetting front to prevent velocity spikes from $u = uh / h$ on near-dry cells.

## Repository Contents

* **Simulation & analysis scripts** — single-case runs and parametric sweeps across amplitude, depth, and slope.
* **Visualizations & animations** — profile plots and 3D animations of the water surface above the bathymetry (`matplotlib`, `FuncAnimation`).
* **Presentation (LaTeX / Beamer)** — slides covering the physical model, numerical challenges on the wetting front, scaling comparison, and conclusions.

## Stack

* Python, `numpy`, `matplotlib`, `PyMPDATA`