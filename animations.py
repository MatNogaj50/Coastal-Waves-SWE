import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from coastal_waves import run_single_case

greaterHeight = 5.0
amplitude = 0.4

output, eta_max, bathymetry, gridLength = run_single_case(amplitude=amplitude,
                                                        incline=0.5,
                                                        greaterHeight=greaterHeight,
                                                        lowerHeight=0.0,
                                                        dx=0.4,
                                                        cfl_target=0.4,
                                                        outfreq=5)

bathymetry2D = np.tile(bathymetry, (10, 1))
nx = len(bathymetry)
xi, yi = np.indices((10, nx))
zlim = (-1.05 * greaterHeight, 12*amplitude)

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={"projection": "3d"})

def update(i):
    ax.clear()
    frame2D = np.tile(output["h"][i], (10, 1))
    water_surface = np.where(frame2D > 1e-4, frame2D + bathymetry2D, np.nan)

    ax.plot_surface(xi + 0.5, yi + 0.5, bathymetry2D, cmap="terrain", alpha=0.55, linewidth=0, antialiased=False)
    ax.plot_wireframe(xi + 0.5, yi + 0.5, water_surface, color="royalblue", linewidth=0.6)
    cnt = ax.contourf(xi + 0.5, yi + 0.5, bathymetry2D, zdir="z", offset=zlim[0], cmap="viridis", alpha=0.8)

    ax.set_zlim(zlim)
    ax.set_ylim((0, 40))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        # axis.pane.set_edgecolor("black")
        axis.pane.set_alpha(1)
    ax.set_box_aspect((1, 4, 1))
    ax.grid(False)
    ax.set_xticks([])
    ax.set_zticks([])
    ax.set_yticks(np.arange(0, nx, 40))
    # ax.set_xlabel("y / dy", labelpad=10)
    ax.set_ylabel("x / dx", labelpad=14)
    # ax.set_zlabel("z [m]", labelpad=14)
    ax.set_title(f"Nabieganie fali na brzeg (klatka {i + 1}/{len(output['h'])})")
    ax.set_proj_type("ortho")
    return []

anim = animation.FuncAnimation(fig, update, frames=len(output["h"]), interval=50)
anim.save("animations/fala_brzeg_2d.gif", writer="pillow", fps=20)
plt.close(fig)