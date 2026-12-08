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
        stepper = Stepper(options=options, grid=(self.gridLength,))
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

    def _update_courant_numbers(self, *, mask: np.ndarray, dt_over_dx: float):
        velocity = np.where(mask, np.nan, 0)
        np.divide(self["uh"], self['h'], where=mask, out=velocity)

        all_but_last = slice(None, -1)
        all_but_first_and_last = slice(1, -1)

        velocity_at_cell_boundaries = velocity[all_but_last] + np.diff(velocity) / 2.0
        courant_number = self.advector.get_component(0)[all_but_first_and_last]
        # courant_number[:] = velocity_at_cell_boundaries * dt_over_dx
        courant_number[:] = np.clip(velocity_at_cell_boundaries * dt_over_dx, -1.0, 1.0)
        assert np.amax(np.abs(courant_number)) <= 1.0

    def __call__(self, *, g: float, dt_over_dx: float, outfreq: int, eps: float=1e-3):
        output = {k: [] for k in self.solvers.keys()}
        wet = self['h'] > eps
        if np.any(wet):
            etaMax = float(np.max(self['h'][wet] + self.bathymetry[wet]))
        else:
            etaMax = 0.0

        h0Max = float(np.max(-self.bathymetry))
        cMax = np.sqrt(g * h0Max)
        totalTime = 1.4 * (self.gridLength * self.dx) / cMax
        dt = dt_over_dx * self.dx
        nt = int(np.ceil(totalTime / dt))
        for it in range(nt + 1):
            if it != 0:
                mask = self['h'] > eps
                self._update_courant_numbers(mask=mask, dt_over_dx=dt_over_dx)
                self.solvers["h"].advance(n_steps=1)
                self._apply_half_rhs(g_times_dt_over_dx=g * dt_over_dx)
                self.solvers["uh"].advance(n_steps=1)
                self._apply_half_rhs(g_times_dt_over_dx=g * dt_over_dx)
                wet = self['h'] > eps
                if np.any(wet):
                    etaMax = max(etaMax, float(np.max(self['h'][wet] + self.bathymetry[wet])))
            if it % outfreq == 0:
                for key in self.solvers.keys():
                    output[key].append(self[key].copy())
        return output, etaMax


def get_initial_impulse(amplitude: float, gridLength: float, dx: float, sigma: float = 4.0):
    x0 = gridLength * 3 / 4
    x = np.linspace(0, gridLength, int(round(gridLength / dx)) + 1)
    return amplitude * np.exp(-0.5 * ((x - x0) / sigma) ** 2)

def get_bathymetry_and_length(incline: float, dx: float, greaterHeight: float, lowerHeight: float = 0.0):
    shoreLength = ( greaterHeight - lowerHeight) / incline
    gridLength = 2 * shoreLength if shoreLength >= 50 * dx else 100 * dx
    numOfGridCells = int(round(gridLength / dx))
    x = np.linspace(0, gridLength, numOfGridCells + 1)
    bathymetry = lowerHeight + incline * x
    bathymetry[ bathymetry > greaterHeight ] = greaterHeight
    return -1.0 * bathymetry, gridLength

def get_uh_initial(bathymetry: np.ndarray, impulse: np.ndarray, g: float):
    h0_right = -bathymetry[-1]
    u_initial = -np.sqrt(g / h0_right) * impulse
    uh_initial = (h0_right + impulse) * u_initial
    return uh_initial

def run_single_case(*,
                    amplitude: float,
                    incline: float,
                    greaterHeight: float,
                    dx: float,
                    cfl_target: float,
                    outfreq: int,
                    lowerHeight: float = 0.0,
                    g: float = 9.81
                    ):
    print(dx)
    bathymetry, gridLength = get_bathymetry_and_length(incline=incline,
                                                       dx=dx,
                                                       greaterHeight=greaterHeight,
                                                       lowerHeight=lowerHeight
                                                       )
    impulse = get_initial_impulse(amplitude=amplitude, gridLength=gridLength, dx=dx)
    h_initial = impulse - bathymetry
    uh_initial = get_uh_initial(bathymetry=bathymetry, impulse=impulse, g=g)

    c_max = np.sqrt( g * ( greaterHeight + amplitude ))
    dt_over_dx = cfl_target / c_max

    integrator = ShallowWaterEquationsIntegratorWithBathymetry(
                h_initial=h_initial,
                uh_initial=uh_initial,
                bathymetry=bathymetry,
                dx=dx)
    output, eta_max = integrator(g=g, dt_over_dx=dt_over_dx, outfreq=outfreq)
    return output, eta_max, bathymetry, gridLength