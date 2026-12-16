# Quantum_Hala_Attractor 



# ================================================================
# Quantum_Hala_Attractor_V1.py
# ================================================================
#
# Quantum Hala Attractor V1
#
# Lorenz Dynamical System
# Original Hala Cubic Feedback
# Finite-Time Lyapunov Exponents
# Adaptive Chaos Control
# Four Quantum Control Protocols
# Qiskit Coherent Interference
# Lobe-Conditional Joint Distribution
# Exact Global MAP
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# ================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import csv
import math
import random
import hashlib

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)


# ================================================================
# CONFIGURATION
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4738_k100.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4738_k100_loto_2991.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4738_k100_loto_plus_1747.csv"),
)



N = 39
K = 7

MAX_RUN = 4

TOTAL_COMBINATIONS = math.comb(N, K)

TRAIN_RATIO = 0.65
VALIDATION_RATIO = 0.175

SIGMA = 10.0
RHO = 28.0
BETA = 8.0 / 3.0

DT = 0.01

PILOT_STEPS = 12
FLOW_STEPS = 24

PROTOCOLS = 4

BATCH_SIZE = 64

ADDRESS_DIMENSION = 64
BATCH_DIMENSION = 64

PROTOCOL_QUBITS = 2
ADDRESS_QUBITS = 6
BATCH_QUBITS = 6

TOTAL_QUBITS = (
    PROTOCOL_QUBITS
    + ADDRESS_QUBITS
    + BATCH_QUBITS
)

GAMMA_GRID = (
    0.0015,
    0.0030,
    0.0050,
)

SWITCH_GRID = (
    0.33,
    0.67,
)

POWER_GRID = (
    -1.00,
    -0.50,
    -0.25,
    -0.10,
    -0.05,
    -0.02,
    0.02,
    0.05,
    0.10,
    0.25,
    0.50,
    1.00,
)

LOBE_STRENGTH_GRID = (
    0.10,
    0.25,
    0.50,
    0.75,
    1.00,
)

MOMENT_SMOOTHING = 1.0

EPS = 1.0e-14

DETAILS = False


# ================================================================
# PRECOMPUTED COMBINATORIAL QUANTITIES
# ================================================================

COMBINATION_TABLE = np.zeros(
    (N + 1, K + 1),
    dtype=np.float64,
)

for size in range(N + 1):

    for count in range(K + 1):

        if count <= size:

            COMBINATION_TABLE[
                size,
                count,
            ] = math.comb(
                size,
                count,
            )


# ================================================================
# DATA STRUCTURES
# ================================================================

@dataclass
class FlowHistory:

    initial: np.ndarray
    lyapunov: np.ndarray
    controller: np.ndarray


@dataclass
class QuantumHistory:

    log_signal: np.ndarray
    lobe: np.ndarray


@dataclass
class Calibration:

    gamma: float
    switch: float

    power: float
    lobe_strength: float

    validation_nll: float


@dataclass
class DistributionData:

    log_signal: np.ndarray
    lobe: np.ndarray

    observed_count: np.ndarray
    observed_signal: np.ndarray

    positive_size: np.ndarray


@dataclass
class PredictionResult:

    filename: str
    digest: str

    combination: tuple

    log_signal: np.ndarray
    lobe: np.ndarray
    offsets: np.ndarray

    log_probability: float

    calibration: Calibration


# ================================================================
# CSV INPUT
# ================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl nije pronadjen: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        lines = [
            line.strip()
            for line in file
            if line.strip()
        ]

    if not lines:

        raise ValueError(
            f"Prazan CSV: {path.name}"
        )

    first = lines[0]

    if ";" in first:
        delimiter = ";"

    elif "," in first:
        delimiter = ","

    elif "\t" in first:
        delimiter = "\t"

    else:
        delimiter = None

    rows = []

    for line_number, line in enumerate(
        lines,
        start=1,
    ):

        if delimiter is None:

            fields = line.split()

        else:

            fields = next(
                csv.reader(
                    [line],
                    delimiter=delimiter,
                )
            )

        fields = [
            field.strip()
            for field in fields
        ]

        if len(fields) != K:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Ocekivano je sedam brojeva."
            )

        try:

            values = [
                int(field)
                for field in fields
            ]

        except ValueError as exc:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Neispravan celobrojni podatak."
            ) from exc

        if len(set(values)) != K:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Duplirani brojevi."
            )

        if min(values) < 1 or max(values) > N:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Broj izvan intervala 1-39."
            )

        rows.append(
            sorted(values)
        )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    if len(draws) < 150:

        raise ValueError(
            f"{path.name} | Nedovoljno istorijskih kola."
        )

    return draws


def encode_draws(draws):

    binary = np.zeros(
        (len(draws), N),
        dtype=np.float64,
    )

    binary[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = 1.0

    if not np.all(
        binary.sum(axis=1) == K
    ):

        raise RuntimeError(
            "Neispravno binarno kodiranje."
        )

    return binary


# ================================================================
# BASIC UTILITIES
# ================================================================

def format_combination(values):

    return " ".join(
        f"{int(value):02d}"
        for value in values
    )


def maximum_run(values):

    values = tuple(
        sorted(values)
    )

    if not values:
        return 0

    current = 1
    longest = 1

    for left, right in zip(
        values[:-1],
        values[1:],
    ):

        if right == left + 1:
            current += 1

        else:
            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def check_combination(
    values,
    enforce_run=True,
):

    if len(values) != K:

        raise RuntimeError(
            "NEXT nema sedam brojeva."
        )

    if len(set(values)) != K:

        raise RuntimeError(
            "NEXT sadrzi duplikate."
        )

    if min(values) < 1 or max(values) > N:

        raise RuntimeError(
            "NEXT je izvan intervala 1-39."
        )

    if tuple(sorted(values)) != tuple(values):

        raise RuntimeError(
            "NEXT nije sortiran."
        )

    if enforce_run:

        if maximum_run(values) > MAX_RUN:

            raise RuntimeError(
                "Prekoracen maksimalni uzastopni niz."
            )


def safe_log(values):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    result = np.full(
        values.shape,
        -np.inf,
        dtype=np.float64,
    )

    positive = values > 0.0

    result[positive] = np.log(
        values[positive]
    )

    return result


# ================================================================
# HISTORICAL STATE CONSTRUCTION
# ================================================================
#
# Svaki broj ima trodimenzionalno stanje.
#
# x  kratkorocna promena
# y  promena izmedju vremenskih skala
# z  akumulirana energija istorijskih promena
#
# Sve koordinate se racunaju hronoloski.
#
# Stanje nakon kola t koristi se za predikciju
# narednog kola t+1.
#
# ================================================================

def historical_initial_states(binary):

    count = len(binary)

    initial = np.empty(
        (count, N, 3),
        dtype=np.float64,
    )

    center = K / N

    fast = np.zeros(
        N,
        dtype=np.float64,
    )

    middle = np.zeros_like(
        fast
    )

    slow = np.zeros_like(
        fast
    )

    energy = np.zeros_like(
        fast
    )

    previous = np.zeros_like(
        fast
    )

    for t in range(count):

        observation = (
            binary[t] - center
        )

        innovation = (
            observation - previous
        )

        fast = (
            0.55 * fast
            + 0.45 * observation
        )

        middle = (
            0.85 * middle
            + 0.15 * observation
        )

        slow = (
            0.965 * slow
            + 0.035 * observation
        )

        energy = (
            0.90 * energy
            + 0.10 * innovation ** 2
        )

        x = (
            13.0
            * np.tanh(
                3.0 * (fast - slow)
                + 0.55 * innovation
            )
        )

        y = (
            16.0
            * np.tanh(
                4.0 * (middle - slow)
                + 1.2 * fast
            )
        )

        z = (
            13.0
            + 18.0
            * np.tanh(
                2.0 * energy
                + np.abs(
                    fast - middle
                )
            )
        )

        initial[
            t,
            :,
            0,
        ] = x

        initial[
            t,
            :,
            1,
        ] = y

        initial[
            t,
            :,
            2,
        ] = z

        previous = observation.copy()

    if not np.all(
        np.isfinite(initial)
    ):

        raise RuntimeError(
            "Neispravno pocetno dinamicko stanje."
        )

    return initial


# ================================================================
# LORENZ SYSTEM WITH HALA OPERATOR
# ================================================================
#
# dx/dt = sigma (y-x)
#
# dy/dt = x (rho-z) - y
#
# dz/dt = xy - beta*z - gamma*(x^2+y^2)*z
#
# ================================================================

def hala_derivative(
    x,
    y,
    z,
    gamma,
):

    dx = SIGMA * (
        y - x
    )

    dy = (
        x * (RHO - z)
        - y
    )

    radius_squared = (
        x * x
        + y * y
    )

    dz = (
        x * y
        - BETA * z
        - gamma
        * radius_squared
        * z
    )

    return (
        dx,
        dy,
        dz,
    )


# ================================================================
# FOURTH-ORDER RUNGE-KUTTA
# ================================================================

def rk4_step(
    x,
    y,
    z,
    gamma,
    dt=DT,
):

    (
        k1x,
        k1y,
        k1z,
    ) = hala_derivative(
        x,
        y,
        z,
        gamma,
    )

    (
        k2x,
        k2y,
        k2z,
    ) = hala_derivative(
        x + 0.5 * dt * k1x,
        y + 0.5 * dt * k1y,
        z + 0.5 * dt * k1z,
        gamma,
    )

    (
        k3x,
        k3y,
        k3z,
    ) = hala_derivative(
        x + 0.5 * dt * k2x,
        y + 0.5 * dt * k2y,
        z + 0.5 * dt * k2z,
        gamma,
    )

    (
        k4x,
        k4y,
        k4z,
    ) = hala_derivative(
        x + dt * k3x,
        y + dt * k3y,
        z + dt * k3z,
        gamma,
    )

    factor = dt / 6.0

    next_x = (
        x
        + factor
        * (
            k1x
            + 2.0 * k2x
            + 2.0 * k3x
            + k4x
        )
    )

    next_y = (
        y
        + factor
        * (
            k1y
            + 2.0 * k2y
            + 2.0 * k3y
            + k4y
        )
    )

    next_z = (
        z
        + factor
        * (
            k1z
            + 2.0 * k2z
            + 2.0 * k3z
            + k4z
        )
    )

    return (
        next_x,
        next_y,
        next_z,
    )


# ================================================================
# VARIATIONAL LORENZ EQUATIONS
# ================================================================
#
# Lokalna tangentna evolucija:
#
# dM/dt = J(x,y,z) M
#
# M(0) = I
#
# J je Jakobijan Lorenz-Hala sistema.
#
# ================================================================

def variational_derivative(
    state,
    tangent,
    gamma,
):

    x = state[..., 0]
    y = state[..., 1]
    z = state[..., 2]

    dx, dy, dz = hala_derivative(
        x,
        y,
        z,
        gamma,
    )

    state_derivative = np.stack(
        (
            dx,
            dy,
            dz,
        ),
        axis=-1,
    )

    mx = tangent[..., 0, :]
    my = tangent[..., 1, :]
    mz = tangent[..., 2, :]

    dmx = SIGMA * (
        my - mx
    )

    dmy = (
        (RHO - z)[..., None]
        * mx
        - my
        - x[..., None]
        * mz
    )

    jzx = (
        y - 2.0 * gamma * x * z
    )

    jzy = (
        x - 2.0 * gamma * y * z
    )

    jzz = (
        -BETA
        - gamma
        * (
            x * x
            + y * y
        )
    )

    dmz = (
        jzx[..., None] * mx
        + jzy[..., None] * my
        + jzz[..., None] * mz
    )

    tangent_derivative = np.stack(
        (
            dmx,
            dmy,
            dmz,
        ),
        axis=-2,
    )

    return (
        state_derivative,
        tangent_derivative,
    )


def variational_rk4_step(
    state,
    tangent,
    gamma,
    dt=DT,
):

    s1, m1 = variational_derivative(
        state,
        tangent,
        gamma,
    )

    s2, m2 = variational_derivative(
        state + 0.5 * dt * s1,
        tangent + 0.5 * dt * m1,
        gamma,
    )

    s3, m3 = variational_derivative(
        state + 0.5 * dt * s2,
        tangent + 0.5 * dt * m2,
        gamma,
    )

    s4, m4 = variational_derivative(
        state + dt * s3,
        tangent + dt * m3,
        gamma,
    )

    next_state = (
        state
        + dt / 6.0
        * (
            s1
            + 2.0 * s2
            + 2.0 * s3
            + s4
        )
    )

    next_tangent = (
        tangent
        + dt / 6.0
        * (
            m1
            + 2.0 * m2
            + 2.0 * m3
            + m4
        )
    )

    return (
        next_state,
        next_tangent,
    )


# ================================================================
# FINITE-TIME LYAPUNOV EXPONENT
# ================================================================
#
# lambda_T = log(sigma_max(M(T))) / T
#
# Pilot putanja koristi gamma = 0.
#
# Jacobian se integrise zajedno sa Lorenzovim
# stanjem istom RK4 metodom.
#
# Rezultat meri lokalnu osetljivost konstruisanog
# dinamickog sistema tokom konacnog vremena.
#
# ================================================================

def finite_time_lyapunov(
    initial,
    steps=PILOT_STEPS,
):

    state = np.asarray(
        initial,
        dtype=np.float64,
    ).copy()

    tangent_shape = (
        state.shape[:-1]
        + (3, 3)
    )

    tangent = np.broadcast_to(
        np.eye(
            3,
            dtype=np.float64,
        ),
        tangent_shape,
    ).copy()

    for _ in range(steps):

        state, tangent = (
            variational_rk4_step(
                state,
                tangent,
                gamma=0.0,
            )
        )

    singular_values = np.linalg.svd(
        tangent,
        compute_uv=False,
    )

    largest = singular_values[
        ...,
        0,
    ]

    if np.any(
        largest <= 0.0
    ):

        raise RuntimeError(
            "Neispravna singularna vrednost."
        )

    exponent = (
        np.log(largest)
        / (steps * DT)
    )

    if not np.all(
        np.isfinite(exponent)
    ):

        raise RuntimeError(
            "Neispravan Ljapunovljev eksponent."
        )

    return exponent


def build_flow_history(binary):

    initial = historical_initial_states(
        binary
    )

    count = len(initial)

    lyapunov = np.empty(
        (count, N),
        dtype=np.float64,
    )

    for start in range(
        0,
        count,
        BATCH_SIZE,
    ):

        stop = min(
            start + BATCH_SIZE,
            count,
        )

        lyapunov[
            start:stop
        ] = finite_time_lyapunov(
            initial[
                start:stop
            ]
        )

    # Adaptivna jacina kontrole iz lokalne
    # nestabilnosti pilot putanje.

    controller = (
        0.75
        + 0.25
        * np.tanh(
            lyapunov / 8.0
        )
    )

    if np.any(
        controller <= 0.0
    ):

        raise RuntimeError(
            "Neispravna adaptivna kontrola."
        )

    return FlowHistory(
        initial=initial,
        lyapunov=lyapunov,
        controller=controller,
    )


# ================================================================
# FOUR HALA CONTROL PROTOCOLS
# ================================================================
#
# V1 adaptacija vremenskih protokola.
#
# 0  QUENCH
#    Konstantna kontrola.
#
# 1  SAMPLING
#    Deterministicki periodican impuls.
#
# 2  DEFERRAL
#    Odlozeno ukljucivanje kontrole.
#
# 3  STOP AND RELEASE
#    Pocetna kontrola i kasnije oslobadjanje.
#
# U programu nema slucajnog generisanja impulsa.
#
# ================================================================

def protocol_schedule(
    switch,
    steps=FLOW_STEPS,
):

    if not (
        0.0 < switch < 1.0
    ):

        raise ValueError(
            "Neispravan trenutak promene rezima."
        )

    time = (
        np.arange(
            steps,
            dtype=np.float64,
        )
        + 0.5
    ) / steps

    quench = np.ones(
        steps,
        dtype=np.float64,
    )

    sampling = (
        0.5
        + 0.5
        * np.cos(
            4.0
            * math.pi
            * time
        )
    )

    deferral = np.clip(
        (time - switch)
        / (1.0 - switch),
        0.0,
        1.0,
    )

    release = (
        time < switch
    ).astype(
        np.float64
    )

    result = np.column_stack(
        (
            quench,
            sampling,
            deferral,
            release,
        )
    )

    return result


# ================================================================
# CONTROLLED ATTRACTOR EVOLUTION
# ================================================================

def evolve_protocols(
    initial,
    controller,
    gamma,
    switch,
):

    batch = len(initial)

    shape = (
        batch,
        N,
        PROTOCOLS,
    )

    x = np.broadcast_to(
        initial[
            :,
            :,
            0,
            None,
        ],
        shape,
    ).copy()

    y = np.broadcast_to(
        initial[
            :,
            :,
            1,
            None,
        ],
        shape,
    ).copy()

    z = np.broadcast_to(
        initial[
            :,
            :,
            2,
            None,
        ],
        shape,
    ).copy()

    schedule = protocol_schedule(
        switch
    )

    local_gamma = (
        gamma
        * controller[
            :,
            :,
            None,
        ]
    )

    # Akumulirani dinamicki pravac putanje.

    winding = np.zeros(
        shape,
        dtype=np.float64,
    )

    accumulated_energy = np.zeros(
        shape,
        dtype=np.float64,
    )

    for step in range(FLOW_STEPS):

        current_gamma = (
            local_gamma
            * schedule[
                step,
                None,
                None,
                :,
            ]
        )

        next_x, next_y, next_z = (
            rk4_step(
                x,
                y,
                z,
                current_gamma,
            )
        )

        cross = (
            x * next_y
            - y * next_x
        )

        dot = (
            x * next_x
            + y * next_y
        )

        winding += np.arctan2(
            cross,
            dot,
        )

        accumulated_energy += (
            next_x * next_x
            + next_y * next_y
            + next_z * next_z
        )

        x = next_x
        y = next_y
        z = next_z

    accumulated_energy /= (
        FLOW_STEPS
    )

    if not (
        np.all(np.isfinite(x))
        and np.all(np.isfinite(y))
        and np.all(np.isfinite(z))
        and np.all(np.isfinite(winding))
        and np.all(
            np.isfinite(
                accumulated_energy
            )
        )
    ):

        raise RuntimeError(
            "Divergencija dinamickog sistema."
        )

    return (
        x,
        y,
        z,
        winding,
        accumulated_energy,
    )


# ================================================================
# QUANTUM HALA INTERFERENCE
# ================================================================
#
# 14 qubita:
#
# q0-q1   cetiri kontrolna protokola
# q2-q7   39 adresiranih brojeva
# q8-q13  do 64 hronoloska uzorka
#
# Registar istorijskih uzoraka sluzi za
# grupisanje nezavisnih simulacija.
#
# Kvantne kapije deluju samo na protokole.
#
# Nema prenosa informacija izmedju
# razlicitih istorijskih uzoraka.
#
# ================================================================

class QuantumHalaCircuit:

    def __init__(self):

        circuit = QuantumCircuit(
            PROTOCOL_QUBITS
        )

        circuit.cp(
            math.pi / 3.0,
            0,
            1,
        )

        circuit.h(0)

        circuit.crz(
            math.pi / 4.0,
            0,
            1,
        )

        circuit.h(1)

        self.circuit = circuit

        self.orientation = np.array(
            [
                1.0,
                -1.0,
                1.0,
                -1.0,
            ],
            dtype=np.float64,
        )

        self.phase_offset = np.array(
            [
                0.0,
                math.pi / 7.0,
                -math.pi / 5.0,
                math.pi / 3.0,
            ],
            dtype=np.float64,
        )

    def encode(
        self,
        x,
        y,
        z,
        winding,
        energy,
        lyapunov,
    ):

        # Lorenzove koordinate i dinamika putanje
        # odredjuju fazu svake kontrolne grane.

        radial = np.sqrt(
            x * x
            + y * y
        )

        coordinate_phase = (
            0.85
            * np.tanh(x / 14.0)
            + 0.55
            * np.tanh(y / 18.0)
            + 0.50
            * np.tanh(
                (z - 25.0) / 15.0
            )
        )

        trajectory_phase = (
            0.65
            * np.tanh(winding)
            + 0.35
            * np.tanh(
                lyapunov[
                    :,
                    :,
                    None,
                ] / 10.0
            )
        )

        phase = (
            self.orientation[
                None,
                None,
                :,
            ]
            * (
                coordinate_phase
                + trajectory_phase
            )
            + self.phase_offset[
                None,
                None,
                :,
            ]
        )

        magnitude = (
            1.0
            + 0.35
            * np.tanh(
                radial / 18.0
            )
            + 0.20
            * np.tanh(
                energy / 900.0
            )
        )

        amplitude = (
            magnitude
            * np.exp(
                1j * phase
            )
        )

        # Svaki istorijski uzorak ima zasebnu
        # normalizaciju pre zajednickog pakovanja.

        norms = np.sqrt(
            np.sum(
                np.abs(
                    amplitude
                ) ** 2,
                axis=(1, 2),
                keepdims=True,
            )
        )

        if np.any(norms <= EPS):

            raise RuntimeError(
                "Nulta norma Hala amplituda."
            )

        amplitude /= norms

        return amplitude

    def predict(
        self,
        x,
        y,
        z,
        winding,
        energy,
        lyapunov,
        verify=False,
    ):

        batch = len(x)

        if batch > BATCH_DIMENSION:

            raise ValueError(
                "Prevelik blok kvantnih uzoraka."
            )

        amplitude = self.encode(
            x,
            y,
            z,
            winding,
            energy,
            lyapunov,
        )

        packed = np.zeros(
            (
                BATCH_DIMENSION,
                ADDRESS_DIMENSION,
                PROTOCOLS,
            ),
            dtype=np.complex128,
        )

        packed[
            :batch,
            :N,
            :,
        ] = (
            amplitude
            / math.sqrt(batch)
        )

        flat = np.ascontiguousarray(
            packed.reshape(-1),
            dtype=np.complex128,
        )

        initial = Statevector(
            flat
        )

        # Stvarna Qiskit interferencija.
        #
        # Prediktivna raspodela koristi izlazne
        # amplitude ove kvantne evolucije.

        evolved = initial.evolve(
            self.circuit,
            qargs=[0, 1],
        )

        output = evolved.data.reshape(
            BATCH_DIMENSION,
            ADDRESS_DIMENSION,
            PROTOCOLS,
        )

        active = (
            output[
                :batch,
                :N,
                :,
            ].copy()
            * math.sqrt(batch)
        )

        born = (
            np.abs(active) ** 2
        )

        if verify:

            norm = float(
                np.vdot(
                    evolved.data,
                    evolved.data,
                ).real
            )

            if abs(norm - 1.0) > 1.0e-10:

                raise RuntimeError(
                    "Qiskit stanje nije normalizovano."
                )

            row_norm = born.sum(
                axis=(1, 2)
            )

            if not np.allclose(
                row_norm,
                1.0,
                atol=1.0e-10,
                rtol=1.0e-10,
            ):

                raise RuntimeError(
                    "Narusen normativ istorijskog uzorka."
                )

            leakage = float(
                np.sum(
                    np.abs(
                        output[
                            :batch,
                            N:,
                            :,
                        ]
                    ) ** 2
                )
                + np.sum(
                    np.abs(
                        output[batch:]
                    ) ** 2
                )
            )

            if leakage > 1.0e-12:

                raise RuntimeError(
                    "Curenje kvantnih adresa."
                )

        # Dva komplementarna izlazna sektora.
        #
        # Paritet izlaznog protokolskog registra.

        even = (
            born[:, :, 0]
            + born[:, :, 3]
        )

        odd = (
            born[:, :, 1]
            + born[:, :, 2]
        )

        total = even + odd

        if np.any(total <= EPS):

            raise RuntimeError(
                "Nulta lokalna Born masa."
            )

        # Ograniceni kontrast interferencije.

        contrast = (
            (even - odd)
            / total
        )

        # Born masa i koherentni kontrast
        # odredjuju individualni kvantni signal.

        log_signal = (
            np.log(
                np.maximum(
                    total * N,
                    EPS,
                )
            )
            + 2.0 * contrast
        )

        log_signal -= log_signal.mean(
            axis=1,
            keepdims=True,
        )

        # Pripadnost lobusu iz zavrsnih stanja
        # svih cetiri kontrolna protokola.

        protocol_mass = (
            np.abs(amplitude) ** 2
        )

        protocol_mass /= (
            protocol_mass.sum(
                axis=2,
                keepdims=True,
            )
        )

        collective_x = np.sum(
            protocol_mass * x,
            axis=2,
        )

        lobe = (
            collective_x >= 0.0
        )

        if not np.all(
            np.isfinite(log_signal)
        ):

            raise RuntimeError(
                "Neispravan kvantni signal."
            )

        return (
            log_signal,
            lobe,
        )


# ================================================================
# QUANTUM HISTORY GENERATION
# ================================================================

def generate_quantum_history(
    flow,
    gamma,
    switch,
    stop=None,
):

    if stop is None:

        stop = len(
            flow.initial
        )

    log_signal = np.empty(
        (stop, N),
        dtype=np.float64,
    )

    lobe = np.empty(
        (stop, N),
        dtype=bool,
    )

    quantum = QuantumHalaCircuit()

    for start in range(
        0,
        stop,
        BATCH_SIZE,
    ):

        end = min(
            start + BATCH_SIZE,
            stop,
        )

        (
            x,
            y,
            z,
            winding,
            energy,
        ) = evolve_protocols(
            flow.initial[
                start:end
            ],
            flow.controller[
                start:end
            ],
            gamma,
            switch,
        )

        (
            local_signal,
            local_lobe,
        ) = quantum.predict(
            x,
            y,
            z,
            winding,
            energy,
            flow.lyapunov[
                start:end
            ],
            verify=(
                start == 0
                or end == stop
            ),
        )

        log_signal[
            start:end
        ] = local_signal

        lobe[
            start:end
        ] = local_lobe

    return QuantumHistory(
        log_signal=log_signal,
        lobe=lobe,
    )


# ================================================================
# CHRONOLOGICAL DISTRIBUTION DATA
# ================================================================
#
# QuantumHistory[t] koristi istoriju do kola t.
#
# Njen stvarni ishod je binary[t+1].
#
# ================================================================

def build_distribution_data(
    history,
    binary,
    transitions=None,
):

    if transitions is None:

        transitions = min(
            len(history.log_signal),
            len(binary) - 1,
        )

    signals = history.log_signal[
        :transitions
    ]

    lobes = history.lobe[
        :transitions
    ]

    outcomes = binary[
        1:transitions + 1
    ]

    if len(outcomes) != transitions:

        raise RuntimeError(
            "Neuskladjeni istorijski prelazi."
        )

    observed_count = np.sum(
        outcomes * lobes,
        axis=1,
    ).astype(
        np.int64
    )

    observed_signal = np.sum(
        outcomes * signals,
        axis=1,
    )

    positive_size = lobes.sum(
        axis=1,
        dtype=np.int64,
    )

    return DistributionData(
        log_signal=signals,
        lobe=lobes,
        observed_count=observed_count,
        observed_signal=observed_signal,
        positive_size=positive_size,
    )


# ================================================================
# LOBE OCCUPANCY DISTRIBUTION
# ================================================================
#
# r = broj izabranih elemenata pozitivnog lobusa.
#
# Moguci broj kombinacija sa r elemenata:
#
# C(n_plus,r) C(n_minus,7-r)
#
# Istorijski model uci odstupanje od
# kombinatorne raspolozivosti svakog r.
#
# ================================================================

def structural_lobe_mass(
    positive_size,
):

    positive_size = np.asarray(
        positive_size,
        dtype=np.int64,
    ).reshape(-1)

    negative_size = (
        N - positive_size
    )

    counts = np.arange(
        K + 1,
        dtype=np.int64,
    )

    positive = COMBINATION_TABLE[
        positive_size[:, None],
        counts[None, :],
    ]

    negative = COMBINATION_TABLE[
        negative_size[:, None],
        K - counts[None, :],
    ]

    mass = (
        positive * negative
    )

    return mass


def learn_lobe_relations(
    data,
    stop,
):

    if stop <= 0:

        raise ValueError(
            "Prazan skup za ucenje lobusa."
        )

    sizes = data.positive_size[
        :stop
    ]

    observed = data.observed_count[
        :stop
    ]

    available = structural_lobe_mass(
        sizes
    )

    expected = (
        available
        / TOTAL_COMBINATIONS
    ).sum(
        axis=0
    )

    actual = np.bincount(
        observed,
        minlength=K + 1,
    ).astype(
        np.float64
    )

    # Stabilizacija odnosa za slabo zastupljene
    # raspodele brojeva izmedju dva lobusa.

    log_ratio = np.log(
        (
            actual
            + MOMENT_SMOOTHING
        )
        / (
            expected
            + MOMENT_SMOOTHING
        )
    )

    if not np.all(
        np.isfinite(log_ratio)
    ):

        raise RuntimeError(
            "Neispravan odnos lobusnih momenata."
        )

    return log_ratio


def lobe_log_probabilities(
    positive_size,
    relation,
    strength,
):

    available = structural_lobe_mass(
        positive_size
    )

    log_mass = (
        safe_log(available)
        + strength
        * relation[None, :]
    )

    maximum = np.max(
        log_mass,
        axis=1,
        keepdims=True,
    )

    shifted = np.exp(
        log_mass - maximum
    )

    normalizer = (
        maximum
        + np.log(
            shifted.sum(
                axis=1,
                keepdims=True,
            )
        )
    )

    return (
        log_mass - normalizer
    )


# ================================================================
# CONDITIONAL ELEMENTARY POLYNOMIALS
# ================================================================
#
# Za svaki lobus L:
#
# E_L(z) = product_(i in L) (1 + w_i z)
#
# Koeficijent uz z^r predstavlja tacnu masu
# izbora r elemenata iz tog lobusa.
#
# w_i = exp(power * quantum_signal_i)
#
# ================================================================

def lobe_polynomials(
    log_signal,
    lobe,
    power,
):

    log_signal = np.asarray(
        log_signal,
        dtype=np.float64,
    )

    lobe = np.asarray(
        lobe,
        dtype=bool,
    )

    if log_signal.ndim == 1:

        log_signal = log_signal[
            None,
            :,
        ]

        lobe = lobe[
            None,
            :,
        ]

    batch, size = log_signal.shape

    weights = np.exp(
        power * log_signal
    )

    if not np.all(
        np.isfinite(weights)
    ):

        raise RuntimeError(
            "Neispravne kvantne tezine."
        )

    positive = np.zeros(
        (
            batch,
            K + 1,
        ),
        dtype=np.float64,
    )

    negative = np.zeros_like(
        positive
    )

    positive[:, 0] = 1.0
    negative[:, 0] = 1.0

    for position in range(size):

        local = weights[
            :,
            position,
        ]

        group = lobe[
            :,
            position,
        ]

        plus_weight = np.where(
            group,
            local,
            0.0,
        )

        minus_weight = np.where(
            group,
            0.0,
            local,
        )

        positive[:, 1:] += (
            plus_weight[:, None]
            * positive[:, :-1].copy()
        )

        negative[:, 1:] += (
            minus_weight[:, None]
            * negative[:, :-1].copy()
        )

    return (
        positive,
        negative,
    )


# ================================================================
# EXACT JOINT DISTRIBUTION
# ================================================================
#
# Za kombinaciju S sa r pozitivnih elemenata:
#
# P(S) =
#
# P(r)
# *
# exp(power * sum_(i in S) signal_i)
# ------------------------------------------------
# E_positive[r] * E_negative[7-r]
#
# Uslovna raspodela unutar svakog r je
# normalizovana pojedinacno.
#
# ================================================================

def conditional_log_normalizers(
    log_signal,
    lobe,
    power,
):

    positive, negative = (
        lobe_polynomials(
            log_signal,
            lobe,
            power,
        )
    )

    return (
        safe_log(positive)
        + safe_log(
            negative[:, ::-1]
        )
    )


def conditional_losses(
    data,
    start,
    stop,
    power,
):

    normalizers = (
        conditional_log_normalizers(
            data.log_signal[
                start:stop
            ],
            data.lobe[
                start:stop
            ],
            power,
        )
    )

    counts = data.observed_count[
        start:stop
    ]

    row = np.arange(
        stop - start
    )

    selected = normalizers[
        row,
        counts,
    ]

    losses = (
        selected
        - power
        * data.observed_signal[
            start:stop
        ]
    )

    if not np.all(
        np.isfinite(losses)
    ):

        raise RuntimeError(
            "Neispravna uslovna verovatnoca."
        )

    return losses


def occupancy_losses(
    data,
    start,
    stop,
    relation,
    strength,
):

    probabilities = (
        lobe_log_probabilities(
            data.positive_size[
                start:stop
            ],
            relation,
            strength,
        )
    )

    counts = data.observed_count[
        start:stop
    ]

    row = np.arange(
        stop - start
    )

    losses = -probabilities[
        row,
        counts,
    ]

    if not np.all(
        np.isfinite(losses)
    ):

        raise RuntimeError(
            "Neispravna verovatnoca lobusa."
        )

    return losses


def evaluate_distribution(
    data,
    start,
    stop,
    relation,
    power,
    strength,
):

    conditional = conditional_losses(
        data,
        start,
        stop,
        power,
    )

    occupancy = occupancy_losses(
        data,
        start,
        stop,
        relation,
        strength,
    )

    losses = (
        conditional + occupancy
    )

    if np.any(
        losses < -1.0e-9
    ):

        raise RuntimeError(
            "Negativan NLL."
        )

    return float(
        losses.mean()
    )


# ================================================================
# CHRONOLOGICAL VALIDATION
# ================================================================

def calibrate_candidate(
    data,
    train_end,
    validation_end,
    gamma,
    switch,
):

    relation = learn_lobe_relations(
        data,
        train_end,
    )

    best_power = None
    best_conditional = math.inf

    # Zbog uslovne faktorizacije ova dva
    # parametra mogu se optimizovati odvojeno.

    for power in POWER_GRID:

        loss = float(
            conditional_losses(
                data,
                train_end,
                validation_end,
                power,
            ).mean()
        )

        if loss < best_conditional:

            best_conditional = loss
            best_power = power

    best_strength = None
    best_occupancy = math.inf

    for strength in LOBE_STRENGTH_GRID:

        loss = float(
            occupancy_losses(
                data,
                train_end,
                validation_end,
                relation,
                strength,
            ).mean()
        )

        if loss < best_occupancy:

            best_occupancy = loss
            best_strength = strength

    if (
        best_power is None
        or best_strength is None
    ):

        raise RuntimeError(
            "Kalibracija nije uspesna."
        )

    return Calibration(
        gamma=float(gamma),
        switch=float(switch),
        power=float(best_power),
        lobe_strength=float(
            best_strength
        ),
        validation_nll=float(
            best_conditional
            + best_occupancy
        ),
    )


def select_control_parameters(
    flow,
    binary,
    train_end,
    validation_end,
):

    best = None

    for gamma in GAMMA_GRID:

        for switch in SWITCH_GRID:

            # Tokom izbora parametara ne racunam
            # predikcije iz testnog perioda.

            history = generate_quantum_history(
                flow,
                gamma,
                switch,
                stop=validation_end,
            )

            data = build_distribution_data(
                history,
                binary,
                transitions=validation_end,
            )

            candidate = calibrate_candidate(
                data,
                train_end,
                validation_end,
                gamma,
                switch,
            )

            if DETAILS:

                print(
                    f"GAMMA {gamma:.6f} | "
                    f"SWITCH {switch:.2f} | "
                    f"NLL {candidate.validation_nll:.10f}"
                )

            if (
                best is None
                or candidate.validation_nll
                < best.validation_nll
            ):

                best = candidate

            del history
            del data

    if best is None:

        raise RuntimeError(
            "Nije izabran Hala protokol."
        )

    return best


# ================================================================
# EXACT LOBE-CONDITIONAL MAP
# ================================================================
#
# Stanje dinamickog programa:
#
# - broj obradjenih brojeva
# - ukupan broj izabranih
# - broj izabranih iz pozitivnog lobusa
# - duzina zavrsnog uzastopnog niza
#
# Po zavrsetku se za svako r dodaje:
#
# log P(r) - log E_positive[r]
#          - log E_negative[7-r]
#
# ================================================================

def distribution_offsets(
    log_signal,
    lobe,
    relation,
    power,
    strength,
):

    positive_size = int(
        np.sum(lobe)
    )

    lobe_probability = (
        lobe_log_probabilities(
            np.array(
                [positive_size]
            ),
            relation,
            strength,
        )[0]
    )

    conditional = (
        conditional_log_normalizers(
            log_signal,
            lobe,
            power,
        )[0]
    )

    offsets = np.full(
        K + 1,
        -np.inf,
        dtype=np.float64,
    )

    valid = (
        np.isfinite(lobe_probability)
        & np.isfinite(conditional)
    )

    offsets[valid] = (
        lobe_probability[valid]
        - conditional[valid]
    )

    return offsets


def update_map_state(
    storage,
    key,
    score,
    values,
):

    previous = storage.get(
        key
    )

    if previous is None:

        storage[key] = (
            score,
            values,
        )

        return

    if score > previous[0]:

        storage[key] = (
            score,
            values,
        )

    elif (
        score == previous[0]
        and values < previous[1]
    ):

        storage[key] = (
            score,
            values,
        )


def exact_lobe_map(
    scores,
    lobe,
    offsets,
    cardinality=K,
    max_run=MAX_RUN,
):

    size = len(scores)

    states = {
        (0, 0, 0): (
            0.0,
            (),
        )
    }

    for position in range(size):

        updated = {}

        remaining_positions = (
            size - position - 1
        )

        value = position + 1

        positive = int(
            lobe[position]
        )

        local_score = float(
            scores[position]
        )

        for (
            count,
            positive_count,
            run,
        ), (
            score,
            values,
        ) in states.items():

            # Broj nije izabran.

            if (
                count
                + remaining_positions
                >= cardinality
            ):

                update_map_state(
                    updated,
                    (
                        count,
                        positive_count,
                        0,
                    ),
                    score,
                    values,
                )

            # Broj je izabran.

            if (
                count < cardinality
                and run < max_run
            ):

                new_count = count + 1

                if (
                    new_count
                    + remaining_positions
                    < cardinality
                ):

                    continue

                update_map_state(
                    updated,
                    (
                        new_count,
                        positive_count
                        + positive,
                        run + 1,
                    ),
                    score
                    + local_score,
                    values
                    + (value,),
                )

        states = updated

        if not states:

            raise RuntimeError(
                "MAP nema dostupnih stanja."
            )

    best_score = -math.inf
    best_values = None

    for (
        count,
        positive_count,
        run,
    ), (
        score,
        values,
    ) in states.items():

        if count != cardinality:
            continue

        offset = float(
            offsets[
                positive_count
            ]
        )

        if not math.isfinite(
            offset
        ):

            continue

        final_score = (
            score + offset
        )

        if (
            final_score > best_score
            or (
                final_score == best_score
                and (
                    best_values is None
                    or values < best_values
                )
            )
        ):

            best_score = final_score
            best_values = values

    if best_values is None:

        raise RuntimeError(
            "Nema dozvoljene MAP kombinacije."
        )

    return (
        best_values,
        float(best_score),
    )


def direct_log_probability(
    values,
    scores,
    lobe,
    offsets,
):

    indices = (
        np.asarray(
            values,
            dtype=np.int64,
        )
        - 1
    )

    positive_count = int(
        np.sum(
            lobe[indices]
        )
    )

    return float(
        scores[
            indices
        ].sum()
        + offsets[
            positive_count
        ]
    )


# ================================================================
# FINAL DISTRIBUTION VERIFICATION
# ================================================================

def verify_final_distribution(
    log_signal,
    lobe,
    offsets,
    power,
):

    positive, negative = (
        lobe_polynomials(
            log_signal,
            lobe,
            power,
        )
    )

    positive = positive[0]
    negative = negative[0]

    masses = (
        positive
        * negative[::-1]
    )

    probabilities = np.zeros(
        K + 1,
        dtype=np.float64,
    )

    valid = np.isfinite(
        offsets
    )

    probabilities[valid] = (
        np.exp(
            offsets[valid]
        )
        * masses[valid]
    )

    total = float(
        probabilities.sum()
    )

    if not math.isclose(
        total,
        1.0,
        rel_tol=1.0e-10,
        abs_tol=1.0e-10,
    ):

        raise RuntimeError(
            "Zavrsna raspodela nije normalizovana."
        )

    if np.any(
        probabilities < 0.0
    ):

        raise RuntimeError(
            "Negativna verovatnoca lobusa."
        )

    return probabilities


# ================================================================
# INTERNAL MATHEMATICAL CHECKS
# ================================================================

def check_hala_operator():

    x = np.array(
        [0.0, 2.0, -3.0],
        dtype=np.float64,
    )

    y = np.array(
        [0.0, -4.0, 5.0],
        dtype=np.float64,
    )

    z = np.array(
        [12.0, 14.0, 16.0],
        dtype=np.float64,
    )

    gamma = 0.003

    dx0, dy0, dz0 = (
        hala_derivative(
            x,
            y,
            z,
            0.0,
        )
    )

    dx1, dy1, dz1 = (
        hala_derivative(
            x,
            y,
            z,
            gamma,
        )
    )

    expected = (
        -gamma
        * (x * x + y * y)
        * z
    )

    if not np.allclose(
        dz1 - dz0,
        expected,
        atol=1.0e-12,
    ):

        raise RuntimeError(
            "Neispravan Hala operator."
        )

    if not np.allclose(
        dx0,
        dx1,
    ):

        raise RuntimeError(
            "Hala operator menja x jednacinu."
        )

    if not np.allclose(
        dy0,
        dy1,
    ):

        raise RuntimeError(
            "Hala operator menja y jednacinu."
        )

    if dz1[0] != dz0[0]:

        raise RuntimeError(
            "Hala operator ne nestaje na osi simetrije."
        )


def check_lorenz_symmetry():

    x = np.array(
        [2.0, 7.0, -4.0]
    )

    y = np.array(
        [3.0, -5.0, 1.0]
    )

    z = np.array(
        [14.0, 21.0, 9.0]
    )

    first = hala_derivative(
        x,
        y,
        z,
        0.003,
    )

    second = hala_derivative(
        -x,
        -y,
        z,
        0.003,
    )

    if not (
        np.allclose(
            first[0],
            -second[0],
        )
        and np.allclose(
            first[1],
            -second[1],
        )
        and np.allclose(
            first[2],
            second[2],
        )
    ):

        raise RuntimeError(
            "Narusen Lorenzov simetrijski identitet."
        )


def check_variational_equations():

    state = np.array(
        [
            [2.0, 3.0, 17.0],
            [-4.0, 7.0, 23.0],
        ],
        dtype=np.float64,
    )

    tangent = np.broadcast_to(
        np.eye(3),
        (2, 3, 3),
    ).copy()

    gamma = 0.003

    _, derivative = (
        variational_derivative(
            state,
            tangent,
            gamma,
        )
    )

    step = 1.0e-6

    for axis in range(3):

        delta = np.zeros_like(
            state
        )

        delta[:, axis] = step

        plus = state + delta
        minus = state - delta

        positive = np.stack(
            hala_derivative(
                plus[:, 0],
                plus[:, 1],
                plus[:, 2],
                gamma,
            ),
            axis=-1,
        )

        negative = np.stack(
            hala_derivative(
                minus[:, 0],
                minus[:, 1],
                minus[:, 2],
                gamma,
            ),
            axis=-1,
        )

        numerical = (
            positive - negative
        ) / (
            2.0 * step
        )

        if not np.allclose(
            numerical,
            derivative[:, :, axis],
            atol=1.0e-6,
            rtol=1.0e-6,
        ):

            raise RuntimeError(
                "Neispravan Jakobijan Hala sistema."
            )


def check_flow_tangent():

    initial = np.array(
        [
            [3.0, 5.0, 18.0],
        ],
        dtype=np.float64,
    )

    tangent = np.eye(
        3,
        dtype=np.float64,
    )[None, :, :]

    _, integrated = (
        variational_rk4_step(
            initial,
            tangent,
            gamma=0.0,
        )
    )

    step = 1.0e-6

    for axis in range(3):

        delta = np.zeros_like(
            initial
        )

        delta[:, axis] = step

        plus = initial + delta
        minus = initial - delta

        pos = np.stack(
            rk4_step(
                plus[:, 0],
                plus[:, 1],
                plus[:, 2],
                0.0,
            ),
            axis=-1,
        )

        neg = np.stack(
            rk4_step(
                minus[:, 0],
                minus[:, 1],
                minus[:, 2],
                0.0,
            ),
            axis=-1,
        )

        numerical = (
            pos - neg
        ) / (
            2.0 * step
        )

        if not np.allclose(
            numerical,
            integrated[:, :, axis],
            atol=1.0e-6,
            rtol=1.0e-6,
        ):

            raise RuntimeError(
                "Neispravna tangentna RK4 evolucija."
            )


def check_zero_gamma():

    index = np.arange(
        N,
        dtype=np.float64,
    )

    initial = np.stack(
        (
            8.0 * np.sin(
                index * 0.23
            ),
            9.0 * np.cos(
                index * 0.31
            ),
            20.0
            + 3.0 * np.sin(
                index * 0.17
            ),
        ),
        axis=-1,
    )[None, :, :]

    controller = np.ones(
        (1, N),
        dtype=np.float64,
    )

    first = evolve_protocols(
        initial,
        controller,
        0.0,
        0.33,
    )

    second = evolve_protocols(
        initial,
        controller,
        0.0,
        0.67,
    )

    for a, b in zip(
        first,
        second,
    ):

        if not np.allclose(
            a,
            b,
            atol=1.0e-11,
        ):

            raise RuntimeError(
                "Gamma nula zavisi od rasporeda kontrole."
            )

        if not np.allclose(
            a,
            a[:, :, :1],
            atol=1.0e-11,
        ):

            raise RuntimeError(
                "Razlicite putanje pri gamma nula."
            )


def check_quantum_circuit():

    index = np.arange(
        N,
        dtype=np.float64,
    )

    initial = np.stack(
        (
            9.0 * np.sin(
                index * 0.21
            ),
            12.0 * np.cos(
                index * 0.17
            ),
            22.0
            + 4.0 * np.cos(
                index * 0.37
            ),
        ),
        axis=-1,
    )[None, :, :]

    lyapunov = (
        finite_time_lyapunov(
            initial
        )
    )

    controller = (
        0.75
        + 0.25
        * np.tanh(
            lyapunov / 8.0
        )
    )

    inactive = evolve_protocols(
        initial,
        controller,
        0.0,
        0.33,
    )

    active = evolve_protocols(
        initial,
        controller,
        0.005,
        0.33,
    )

    quantum = QuantumHalaCircuit()

    first, _ = quantum.predict(
        *inactive,
        lyapunov,
        verify=True,
    )

    second, _ = quantum.predict(
        *active,
        lyapunov,
        verify=True,
    )

    if np.allclose(
        first,
        second,
        atol=1.0e-10,
        rtol=1.0e-10,
    ):

        raise RuntimeError(
            "Hala operator ne utice na kvantnu predikciju."
        )

    # Provera izolacije istorijskih uzoraka.
    #
    # Isti ulaz mora dati isti signal kada
    # se simulira samostalno i u grupi.

    combined = tuple(
        np.concatenate(
            (
                left,
                right,
            ),
            axis=0,
        )
        for left, right in zip(
            inactive,
            active,
        )
    )

    combined_lyapunov = np.concatenate(
        (
            lyapunov,
            lyapunov,
        ),
        axis=0,
    )

    packed_signal, _ = quantum.predict(
        *combined,
        combined_lyapunov,
        verify=True,
    )

    if not np.allclose(
        packed_signal[0],
        first[0],
        atol=1.0e-10,
        rtol=1.0e-10,
    ):

        raise RuntimeError(
            "Mesanje istorijskih kvantnih uzoraka."
        )

    if not np.allclose(
        packed_signal[1],
        second[0],
        atol=1.0e-10,
        rtol=1.0e-10,
    ):

        raise RuntimeError(
            "Neispravna grupna kvantna simulacija."
        )


def check_lobe_combinatorics():

    for positive_size in range(N + 1):

        masses = structural_lobe_mass(
            np.array(
                [positive_size]
            )
        )[0]

        total = float(
            masses.sum()
        )

        if not math.isclose(
            total,
            float(TOTAL_COMBINATIONS),
            rel_tol=1.0e-12,
            abs_tol=1.0e-7,
        ):

            raise RuntimeError(
                "Neispravna kombinatorika lobusa."
            )


def check_lobe_polynomials():

    size = 12

    index = np.arange(
        size,
        dtype=np.float64,
    )

    signal = (
        0.4 * np.sin(
            0.37 * index
        )
    )

    lobe = (
        np.arange(size) % 3
        != 0
    )

    power = 0.7

    positive, negative = (
        lobe_polynomials(
            signal,
            lobe,
            power,
        )
    )

    for group, polynomial in (
        (
            lobe,
            positive[0],
        ),
        (
            ~lobe,
            negative[0],
        ),
    ):

        indices = np.flatnonzero(
            group
        )

        for degree in range(K + 1):

            expected = math.fsum(
                math.exp(
                    power
                    * sum(
                        float(signal[i])
                        for i in selected
                    )
                )
                for selected in combinations(
                    indices,
                    degree,
                )
            )

            if not math.isclose(
                float(polynomial[degree]),
                expected,
                rel_tol=1.0e-10,
                abs_tol=1.0e-10,
            ):

                raise RuntimeError(
                    "Neispravan elementarni polinom."
                )


def check_small_map():

    size = 13
    cardinality = 7

    index = np.arange(
        size,
        dtype=np.float64,
    )

    for variant in range(4):

        scores = (
            0.7
            * np.sin(
                (
                    0.21
                    + 0.13 * variant
                )
                * index
            )
        )

        lobe = (
            (
                np.arange(size)
                + variant
            ) % 3
            != 0
        )

        offsets = (
            0.35
            * np.cos(
                np.arange(
                    cardinality + 1
                )
                * 0.43
            )
        )

        if variant == 2:

            scores[:7] += 3.0

        if variant == 3:

            lobe[:] = False

        for limit in (
            MAX_RUN,
            cardinality,
        ):

            values, score = exact_lobe_map(
                scores,
                lobe,
                offsets,
                cardinality=cardinality,
                max_run=limit,
            )

            brute_score = -math.inf

            for selected in combinations(
                range(1, size + 1),
                cardinality,
            ):

                if maximum_run(
                    selected
                ) > limit:

                    continue

                local_score = (
                    direct_log_probability(
                        selected,
                        scores,
                        lobe,
                        offsets,
                    )
                )

                brute_score = max(
                    brute_score,
                    local_score,
                )

            if not math.isclose(
                score,
                brute_score,
                rel_tol=1.0e-10,
                abs_tol=1.0e-10,
            ):

                raise RuntimeError(
                    "MAP nije saglasan sa potpunom enumeracijom."
                )

            direct = direct_log_probability(
                values,
                scores,
                lobe,
                offsets,
            )

            if not math.isclose(
                direct,
                score,
                rel_tol=1.0e-10,
                abs_tol=1.0e-10,
            ):

                raise RuntimeError(
                    "Neispravan direktni MAP skor."
                )


def check_distribution_boundaries():

    index = np.arange(
        N,
        dtype=np.float64,
    )

    signal = (
        0.6
        * np.sin(
            0.23 * index
        )
    )

    relation = np.linspace(
        -0.4,
        0.4,
        K + 1,
    )

    for positive_size in (
        0,
        1,
        3,
        7,
        19,
        32,
        38,
        39,
    ):

        lobe = (
            np.arange(N)
            < positive_size
        )

        offsets = distribution_offsets(
            signal,
            lobe,
            relation,
            power=0.5,
            strength=0.7,
        )

        verify_final_distribution(
            signal,
            lobe,
            offsets,
            power=0.5,
        )


def run_internal_checks():

    if TOTAL_COMBINATIONS != 15380937:

        raise RuntimeError(
            "Neispravan broj kombinacija."
        )

    if TOTAL_QUBITS != 14:

        raise RuntimeError(
            "Neispravna konfiguracija kubita."
        )

    check_hala_operator()

    check_lorenz_symmetry()

    check_variational_equations()

    check_flow_tangent()

    check_zero_gamma()

    check_quantum_circuit()

    check_lobe_combinatorics()

    check_lobe_polynomials()

    check_small_map()

    check_distribution_boundaries()


# ================================================================
# PROCESS ONE CSV
# ================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    binary = encode_draws(
        draws
    )

    count = len(draws)

    transitions = count - 1

    train_end = int(
        transitions
        * TRAIN_RATIO
    )

    validation_end = int(
        transitions
        * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
    )

    if not (
        1 < train_end
        < validation_end
        < transitions
    ):

        raise RuntimeError(
            "Neispravna hronoloska podela."
        )

    print()
    print(path.name)

    # Istorijska stanja se racunaju pojedinacno
    # bez standardizacije buducim podacima.

    flow = build_flow_history(
        binary
    )

    # Izbor Hala operatora na validaciji.

    best = select_control_parameters(
        flow,
        binary,
        train_end,
        validation_end,
    )

    # Puna istorija izabranog modela.

    controlled_history = (
        generate_quantum_history(
            flow,
            best.gamma,
            best.switch,
        )
    )

    controlled_data = (
        build_distribution_data(
            controlled_history,
            binary,
        )
    )

    # Ponovno ucenje lobusnih odnosa
    # na treningu i validaciji.

    test_relation = learn_lobe_relations(
        controlled_data,
        validation_end,
    )

    test_nll = evaluate_distribution(
        controlled_data,
        validation_end,
        transitions,
        test_relation,
        best.power,
        best.lobe_strength,
    )

    # Kontrolni Lorenzov model bez Hala operatora.

    control_history = (
        generate_quantum_history(
            flow,
            gamma=0.0,
            switch=0.5,
        )
    )

    control_data = (
        build_distribution_data(
            control_history,
            binary,
        )
    )

    control_calibration = (
        calibrate_candidate(
            control_data,
            train_end,
            validation_end,
            gamma=0.0,
            switch=0.5,
        )
    )

    control_relation = learn_lobe_relations(
        control_data,
        validation_end,
    )

    control_nll = evaluate_distribution(
        control_data,
        validation_end,
        transitions,
        control_relation,
        control_calibration.power,
        control_calibration.lobe_strength,
    )

    print(
        f"VALIDACIJA | NLL "
        f"{best.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{test_nll:.8f}"
    )

    print(
        f"GAMMA 0    | NLL "
        f"{control_nll:.8f}"
    )

    print(
        f"DELTA NLL  | "
        f"{control_nll - test_nll:+.8f}"
    )

    print(
        f"GAMMA      | "
        f"{best.gamma:.6f}"
    )

    # Zavrsni model koristi sve poznate prelaze.

    final_relation = learn_lobe_relations(
        controlled_data,
        transitions,
    )

    next_signal = (
        controlled_history.log_signal[
            -1
        ].copy()
    )

    next_lobe = (
        controlled_history.lobe[
            -1
        ].copy()
    )

    offsets = distribution_offsets(
        next_signal,
        next_lobe,
        final_relation,
        best.power,
        best.lobe_strength,
    )

    lobe_mass = verify_final_distribution(
        next_signal,
        next_lobe,
        offsets,
        best.power,
    )

    scores = (
        best.power
        * next_signal
    )

    if not np.all(
        np.isfinite(scores)
    ):

        raise RuntimeError(
            "Neispravni zavrsni skorovi."
        )

    unrestricted, unrestricted_score = (
        exact_lobe_map(
            scores,
            next_lobe,
            offsets,
            cardinality=K,
            max_run=K,
        )
    )

    next_values, next_score = (
        exact_lobe_map(
            scores,
            next_lobe,
            offsets,
            cardinality=K,
            max_run=MAX_RUN,
        )
    )

    check_combination(
        unrestricted,
        enforce_run=False,
    )

    check_combination(
        next_values,
        enforce_run=True,
    )

    direct = direct_log_probability(
        next_values,
        scores,
        next_lobe,
        offsets,
    )

    if not math.isclose(
        direct,
        next_score,
        rel_tol=1.0e-10,
        abs_tol=1.0e-10,
    ):

        raise RuntimeError(
            "Direktna NEXT verovatnoca nije saglasna sa MAP."
        )

    if (
        next_score
        > unrestricted_score
        + 1.0e-10
    ):

        raise RuntimeError(
            "Ograniceni maksimum prelazi slobodni."
        )

    if maximum_run(
        unrestricted
    ) <= MAX_RUN:

        if not math.isclose(
            unrestricted_score,
            next_score,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ):

            raise RuntimeError(
                "Promenjen dozvoljeni slobodni maksimum."
            )

    if next_score > 1.0e-10:

        raise RuntimeError(
            "NEXT verovatnoca prelazi jedan."
        )

    neutral_log_probability = (
        -math.log(
            TOTAL_COMBINATIONS
        )
    )

    if (
        unrestricted_score
        < neutral_log_probability
        - 1.0e-9
    ):

        raise RuntimeError(
            "Maksimalna verovatnoca manja je od proseka."
        )

    if abs(
        unrestricted_score
        - neutral_log_probability
    ) <= 1.0e-12:

        raise RuntimeError(
            "Degenerisana zavrsna raspodela."
        )

    print(
        f"NEXT       | "
        f"{format_combination(next_values)}"
    )

    if maximum_run(
        unrestricted
    ) > MAX_RUN:

        print(
            "PROVERA    | Slobodni maksimum "
            "ima vise od 4 uzastopna broja."
        )

        print(
            f"SLOBODNI   | "
            f"{format_combination(unrestricted)}"
        )

    if DETAILS:

        print(
            f"KOLA       | {count}"
        )

        print(
            f"PRELAZI    | {transitions}"
        )

        print(
            f"TRENING    | {train_end}"
        )

        print(
            f"VALIDACIJA | "
            f"{validation_end - train_end}"
        )

        print(
            f"TEST       | "
            f"{transitions - validation_end}"
        )

        print(
            f"SWITCH     | {best.switch:.6f}"
        )

        print(
            f"POWER      | {best.power:.6f}"
        )

        print(
            f"LOBE       | {best.lobe_strength:.6f}"
        )

        print(
            f"FTLE MIN   | "
            f"{flow.lyapunov[-1].min():.8f}"
        )

        print(
            f"FTLE MAX   | "
            f"{flow.lyapunov[-1].max():.8f}"
        )

        print(
            f"LOBE PLUS  | "
            f"{int(next_lobe.sum())}"
        )

        print(
            f"LOBE MINUS | "
            f"{int((~next_lobe).sum())}"
        )

        print(
            f"LOG P      | {next_score:.12f}"
        )

        print(
            f"P NEXT     | "
            f"{math.exp(next_score):.12e}"
        )

        for r, probability in enumerate(
            lobe_mass
        ):

            print(
                f"LOBE {r}     | "
                f"{probability:.12f}"
            )

    digest = hashlib.sha256(
        draws.tobytes()
    ).hexdigest()

    return PredictionResult(
        filename=path.name,
        digest=digest,
        combination=next_values,
        log_signal=scores.copy(),
        lobe=next_lobe.copy(),
        offsets=offsets.copy(),
        log_probability=next_score,
        calibration=best,
    )


# ================================================================
# DUPLICATE NEXT DIAGNOSTICS
# ================================================================

def inspect_duplicate_results(results):

    for first, second in combinations(
        results,
        2,
    ):

        if (
            first.combination
            != second.combination
        ):

            continue

        print()
        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.filename)
        print(second.filename)

        if first.digest == second.digest:

            print(
                "Identicni ulazni podaci."
            )

            continue

        first_signal = (
            first.log_signal
            - first.log_signal.mean()
        )

        second_signal = (
            second.log_signal
            - second.log_signal.mean()
        )

        signal_difference = float(
            np.max(
                np.abs(
                    first_signal
                    - second_signal
                )
            )
        )

        lobe_difference = int(
            np.count_nonzero(
                first.lobe
                != second.lobe
            )
        )

        valid = (
            np.isfinite(
                first.offsets
            )
            & np.isfinite(
                second.offsets
            )
        )

        if np.any(valid):

            offset_difference = float(
                np.max(
                    np.abs(
                        first.offsets[valid]
                        - second.offsets[valid]
                    )
                )
            )

        else:

            offset_difference = math.inf

        probability_difference = abs(
            first.log_probability
            - second.log_probability
        )

        if (
            signal_difference <= 1.0e-12
            and lobe_difference == 0
            and offset_difference <= 1.0e-12
        ):

            print(
                "Razlicite istorije daju prakticno "
                "iste prediktivne faktore."
            )

            print(
                "Potrebna provera degeneracije modela."
            )

        else:

            print(
                "Razliciti Hala faktori imaju "
                "isti NEXT maksimum."
            )

        print(
            f"DELTA Q    | {signal_difference:.12e}"
        )

        print(
            f"DELTA LOBE | {lobe_difference}"
        )

        print(
            f"DELTA LOG P| {probability_difference:.12e}"
        )


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 66)

    print(
        "Quantum Hala Attractor V1"
    )

    print(
        "Lorenz-Hala | Adaptive Chaos Control | FTLE"
    )

    print(
        "Qiskit 14 Qubits | Four-Protocol Interference"
    )

    print(
        "Conditional Lobe Distribution | Exact Global MAP"
    )

    print("=" * 66)

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV fajl nije pronadjen: {path}"
            )

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

    inspect_duplicate_results(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Hala Attractor V1
Lorenz-Hala | Adaptive Chaos Control | FTLE
Qiskit 14 Qubits | Four-Protocol Interference
Conditional Lobe Distribution | Exact Global MAP
==================================================================

loto7_4738_k100.csv
VALIDACIJA | NLL 16.54787672
TEST       | NLL 16.54792160
GAMMA 0    | NLL 16.54793502
DELTA NLL  | +0.00001342
GAMMA      | 0.001500
NEXT       | 08 09 12 20 21 28 37

loto7_4738_k100_loto_2991.csv
VALIDACIJA | NLL 16.54477906
TEST       | NLL 16.55655914
GAMMA 0    | NLL 16.55642712
DELTA NLL  | -0.00013202
GAMMA      | 0.001500
NEXT       | 07 10 13 17 21 37 39

loto7_4738_k100_loto_plus_1747.csv
VALIDACIJA | NLL 16.54664772
TEST       | NLL 16.54555640
GAMMA 0    | NLL 16.54549093
DELTA NLL  | -0.00006547
GAMMA      | 0.001500
NEXT       | 01 03 05 25 30 31 37

==================================================================
"""



"""
1. One Term with a Factor that Controls Chaos
Hala operator. 
Jedan nelinearni član omogućava kontrolisanje dinamike sistema promenom parametra \(\gamma\).

2. The Hala Attractor Chaotic System
Posebno su interesantna četiri režima upravljanja:
- Quench — smirivanje haotične dinamike.
- Sampling — ispitivanje alternativnih stanja.
- Deferral — odlaganje stabilizacije.
- Stop and Release — zaustavljanje i ponovno pokretanje dinamike.

Primena na NEXT
- Za svaki broj formiram trodimenzionalno dinamičko stanje iz istorijskih prelaza.
- Primenjujem originalni Hala operator na Lorenzov sistem.
- Učim optimalnu vrednost i vremensku promenu parametra \(\gamma\).
- Pratim lokalnu stabilnost pomoću Ljapunovljevih eksponenata.
- Qiskit simulira interferenciju amplituda različitih režima.
- Zajednička kvantna raspodela određuje NEXT sedmorku.
Na nezavisnom testu uporedio sam model sa Hala operatorom i isti model sa \(\gamma=0\).


Lorenzov sistem sa originalnim Hala operatorom. 

V1 uključuje četiri režima upravljanja, lokalne Ljapunovljeve eksponente, Qiskit interferenciju amplituda i zajedničku raspodelu sedmorki prema pripadnosti lobusima atraktora.

Parametar \(\gamma\) i vremenski raspored kontrole biraju se hronološkom validacijom. Kontrolni model sa \(\gamma=0\) prolazi zasebnu kalibraciju.



Tumačenje rezultata 

Ispis	    Značenje
VALIDACIJA	NLL izabranog Hala modela
TEST	    NLL na nezavisnom testnom periodu
GAMMA 0	    NLL kontrolnog Lorenzovog modela
DELTA NLL	Pozitivna vrednost označava poboljšanje
GAMMA	    Izabrana osnovna jačina Hala operatora
NEXT	    Konačna predikcija sedam brojeva


Lorenzova integracija, Ljapunovljevi eksponenti i optimizacija izvršavaju se klasično. 
Qiskit neposredno proizvodi interferencione amplitude za prediktivnu raspodelu. 
Od 14 kubita, dva izvršavaju interferenciju režima, a ostali adresiraju brojeve i nezavisne istorijske uzorke.

Vremenski protokoli su moja deterministička adaptacija. 
Ljapunovljevi eksponenti mere osetljivost konstruisanog sistema.

Matematički sam pregledao Hala operator, Jakobijan, normalizaciju i MAP rekurziju. 
Ugrađene su numeričke provere. 
"""
