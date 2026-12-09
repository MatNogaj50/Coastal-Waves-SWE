import os
os.environ['NUMBA_THREADING_LAYER'] = 'workqueue'
import numpy as np
from PyMPDATA import ScalarField, Solver, Stepper, VectorField, Options, boundary_conditions

class ShallowWaterEquationsIntegratorWithBathymetry:
    def __init__(self,
                *,
                h_initial: np.ndarray,
                uh_initial: np.ndarray,
                bathymetry: np.ndarray,
                dx : float,
                options: Options = None
                ):
        self.dx = dx
        options = options or Options(nonoscillatory=True, infinite_gauge=True)
        self.bathymetry = bathymetry
        self.gridLength = len(h_initial)
        stepper = Stepper(options=options, n_dims=1)
        boundaryConditions = (boundary_conditions.Extrapolated(),)
        advectees = {
            "h": ScalarField(h_initial,
                             halo=options.n_halo,
                             boundary_conditions=boundaryConditions),
            "uh": ScalarField(uh_initial,
                              halo=options.n_halo,
                              boundary_conditions=boundaryConditions),
        }
        self.advector = VectorField(
                                    (np.zeros((self.gridLength + 1)),),
                                    halo=options.n_halo,
                                    boundary_conditions=boundaryConditions)
        self.solvers = { k: Solver(stepper, v, self.advector) for k, v in advectees.items() }

    def __getitem__(self, key):
        return self.solvers[key].advectee.get()
    
    def _apply_half_rhs(self, *, g_times_dt_over_dx: float):
        self["uh"][:] -= .5 * g_times_dt_over_dx * self['h'] * np.gradient(self['h'] + self.bathymetry)

    def _update_courant_numbers(self, *, dt_over_dx: float, eps: float):
        all_but_last = slice(None, -1)
        all_but_first = slice(1, None)

        h = self['h']
        velocity = h * self['uh'] / (h**2 + eps**2)
        velocity_at_cell_boundaries = np.concatenate(([velocity[0]],
                                        (velocity[all_but_last] + velocity[all_but_first]) / 2,
                                        [velocity[-1]]))
        courant_number = self.advector.get_component(0)[:]
        courant_number[:] = velocity_at_cell_boundaries * dt_over_dx
        assert np.amax(np.abs(courant_number)) <= 1.0

    def _shoreline_elevation(self, eps: float):
        wet = self['h'] > eps
        tip = np.argmax(wet)
        return self['h'][tip] + self.bathymetry[tip] if wet[tip] else 0.0

    def __call__(self, *,
                 g: float,
                 dt_over_dx: float,
                 outfreq: int = None,
                 eps: float = 1e-3):
        h0Max = float(np.max(-self.bathymetry))
        cMax = np.sqrt(g * h0Max)
        totalTime = 1.4 * (self.gridLength * self.dx) / cMax
        dt = dt_over_dx * self.dx
        nt = int(np.ceil(totalTime / dt))
        output = {key: [] for key in self.solvers}
        etaMax = 0.0

        for it in range(nt + 1):
            if it != 0:
                self._update_courant_numbers(dt_over_dx=dt_over_dx, eps=eps)
                self.solvers["h"].advance(n_steps=1)
                self._apply_half_rhs(g_times_dt_over_dx=g * dt_over_dx)
                self.solvers["uh"].advance(n_steps=1)
                self._apply_half_rhs(g_times_dt_over_dx=g * dt_over_dx)
            etaMax = max(etaMax, self._shoreline_elevation(eps))
            if outfreq and it % outfreq == 0:
                for key in output:
                    output[key].append(self[key].copy())
        return output, etaMax


def get_initial_impulse(amplitude: float,
                        gridLength: float,
                        dx: float,
                        x0: float,
                        sigma: float = 4.0):
    x = np.linspace(0, gridLength, int(round( gridLength / dx )) + 1 )
    return amplitude * np.exp( -0.5 * ( ( x - x0 ) / sigma ) ** 2 )

def get_bathymetry_and_length(incline: float,
                              dx: float,
                              depth: float,
                              landHeight: float,
                              flatLength: float):
    landLength = landHeight / incline
    shoreLength = depth / incline
    gridLength = landLength + shoreLength + flatLength
    numOfGridCells = int(round( gridLength / dx ))
    x = np.linspace(0, gridLength, numOfGridCells + 1)
    bathymetry = incline * (x - landLength)
    bathymetry[bathymetry > depth] = depth
    return -1.0 * bathymetry, gridLength

def get_uh_initial(bathymetry: np.ndarray, impulse: np.ndarray, g: float):
    depth = -bathymetry[-1]
    u_initial = -np.sqrt(g / depth) * impulse
    uh_initial = (depth + impulse) * u_initial
    return uh_initial

def run_single_case(*,
                    amplitude: float,
                    incline: float,
                    depth: float,
                    dx: float,
                    cTarget: float,
                    outfreq: int=None,
                    g: float=9.81
                    ):
    sigma = np.sqrt(2 * depth**3 / (3 * amplitude))
    bathymetry, gridLength = get_bathymetry_and_length(incline=incline,
                                                       dx=dx,
                                                       depth=depth,
                                                       landHeight=0.5 * depth,
                                                       flatLength=9 * sigma)
    impulse = get_initial_impulse(amplitude=amplitude,
                                  gridLength=gridLength,
                                  dx=dx,
                                  x0=gridLength - 5 * sigma,
                                  sigma=sigma)
    h_initial = np.maximum(impulse - bathymetry, 0.0)
    uh_initial = get_uh_initial(bathymetry=bathymetry,
                                impulse=impulse,
                                g=g)

    cMax = np.sqrt( g * ( depth + amplitude ))
    dt_over_dx = cTarget / cMax

    integrator = ShallowWaterEquationsIntegratorWithBathymetry(
                h_initial=h_initial,
                uh_initial=uh_initial,
                bathymetry=bathymetry,
                dx=dx)
    output, eta_max = integrator(g=g, dt_over_dx=dt_over_dx, outfreq=outfreq)
    return output, eta_max, bathymetry, gridLength