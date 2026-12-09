import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from coastal_waves import run_single_case

depth = 5.0
amplitude = 0.4
outfreq = 10
EPS = 1e-3

output, eta_max, bathymetry, gridLength = run_single_case(amplitude=amplitude,
                                                          incline=0.1,
                                                          depth=depth,
                                                          dx=0.4,
                                                          cTarget=0.4,
                                                          outfreq=outfreq)

shore = int(np.argmax(bathymetry < 0))
view = slice(shore - 40, shore + 110)
cells = np.arange(len(bathymetry))[view]
bathymetry = bathymetry[view]
frames = [h[view] for h in output["h"]]
zlim = (1.05 * bathymetry.min(), 1.1 * bathymetry.max())

ny, nview = 12, len(cells)
xi, yi = np.meshgrid(np.arange(ny), cells, indexing="ij")
bathymetry2D = np.tile(bathymetry, (ny, 1))
beach = LinearSegmentedColormap.from_list("beach", ["#7a5c3a", "#d8c28c", "#86a95f"])
norm = TwoSlopeNorm(vmin=bathymetry.min(), vcenter=0.0, vmax=bathymetry.max())

fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(projection="3d")
ax.plot_surface(xi, yi, bathymetry2D, facecolors=beach(norm(bathymetry2D)),
                shade=False, linewidth=0, antialiased=False)
ax.set_xlim(0, ny - 1)
ax.set_ylim(cells[0], cells[-1])
ax.set_zlim(zlim)
ax.set_box_aspect((0.8, 4, 1.2))
ax.set_proj_type("ortho")
ax.view_init(elev=30, azim=-40)
ax.set_xticks([])
ax.set_yticks(np.arange(cells[0] // 40 * 40 + 40, cells[-1], 40))
ax.set_ylabel("x / dx", labelpad=22)
ax.set_zlabel("z [m]", labelpad=6)
ax.grid(False)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.fill = False
    axis.pane.set_edgecolor("none")
ax.xaxis.line.set_visible(False)
fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.93)
water = []

def update_3d(i):
    while water:
        water.pop().remove()
    wet = frames[i] > EPS
    top = np.where(wet, frames[i] + bathymetry, np.nan)
    water.append(ax.plot_surface(xi, yi, np.tile(top, (ny, 1)), color="#4a90d9",
                                 alpha=0.35, linewidth=0, antialiased=False))
    wall_top = np.where(wet, frames[i] + bathymetry, bathymetry)
    water.append(ax.plot_surface(np.full((2, nview), ny - 1), np.vstack([cells, cells]),
                                 np.vstack([bathymetry, wall_top]), color="#4a90d9",
                                 alpha=0.8, linewidth=0, antialiased=False))
    ax.set_title(f"Nabieganie fali na brzeg, t / dt = {i * outfreq}")
    return []

anim3d = animation.FuncAnimation(fig, update_3d, frames=len(frames), interval=50)
anim3d.save("animations/3D.gif", writer="pillow", fps=20)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.fill_between(cells, bathymetry, zlim[0], color="#c2a878", zorder=2)
ax.axhline(0, color="gray", lw=0.8, ls=":")
ax.set_xlim(cells[0], cells[-1])
ax.set_ylim(zlim)
ax.set_xlabel("x / dx")
ax.set_ylabel("z [m]")
ax.set_title("Nabieganie fali na brzeg (przekrój)")
(surface_line,) = ax.plot([], [], color="navy", lw=1.5, zorder=4)
timer = ax.text(0.98, 0.92, "", transform=ax.transAxes, ha="right", va="top",
                bbox=dict(boxstyle="round", fc="white", ec="gray"))
water = []

def update_2d(i):
    if water:
        water.pop().remove()
    wet = frames[i] > EPS
    top = np.where(wet, frames[i] + bathymetry, bathymetry)
    water.append(ax.fill_between(cells, bathymetry, top, color="#4a90d9", alpha=0.8, zorder=3))
    surface_line.set_data(cells, np.where(wet, top, np.nan))
    timer.set_text(f"t / dt = {i * outfreq}")
    return []

anim2d = animation.FuncAnimation(fig, update_2d, frames=len(frames), interval=50)
anim2d.save("animations/2D.gif", writer="pillow", fps=20)
plt.close(fig)