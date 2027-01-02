"""Physical constants — one home, so a number cannot mean two things.

MODULE  constants (floor 0; imports nothing at all)
ROLE    the ONE place a physical constant is spelled
USED-BY the parsers, the emitters, the transport composer — anywhere a
        conversion between atomic units and the units a file speaks happens
TRAVELS in all three bundles beside a job -- the monitor's
        (`runwrap.members`: the molwatch grammar converts a
        residual with it), a SIESTA vibration's steps' and a PySCF
        script's -- so it
        stays stdlib-only (`execution/architecture.md` § 3.3's rule, *its
        bundle's packages AND travels*: the monitor's, the standard library
        alone)

WHY THIS EXISTS.  A constant spelled at each call site drifts.  Left to
itself the Bohr radius separates into **three values across eight sites**,
differing in the seventh digit::

    0.529177210903
    0.5291772108
    0.529177

The consequence is not theoretical.  Two readers of the same SIESTA ``.XV``
file holding the first and the third return **coordinates 4e-7 apart for the
same file**, which surfaces as a comparison of the two answers failing by
1.6e-6 Å on a gold lattice constant.

The size of the discrepancy is not the point.  A physical constant is a fact
about the universe, not about a module, and eight copies of it are eight things
that can be edited apart.

VALUES are CODATA 2018 throughout: the most recent set the project cites, and
the one most call sites already speak.
"""

from __future__ import annotations

#: 1 Bohr in Ångström.  CODATA 2018.
BOHR_ANGSTROM: float = 0.529177210903

#: 1 Hartree in electronvolt.  CODATA 2018.
HARTREE_EV: float = 27.211386245988

#: 1 Rydberg in electronvolt — half a Hartree, DERIVED rather than typed, so
#: the two cannot drift apart by a digit.  SIESTA speaks Rydberg.
RYDBERG_EV: float = HARTREE_EV / 2.0

#: Boltzmann's constant in eV per kelvin.  CODATA 2018.  SIESTA's
#: ``ElectronicTemperature`` may be written as a temperature OR as an energy,
#: so a reader of it needs this to answer in one unit.
BOLTZMANN_EV_K: float = 8.617333262e-5

#: The same constant in Hartree per kelvin — DERIVED, so the thermochemistry
#: deck's spelling and the validation gate's cannot drift apart.
BOLTZMANN_HARTREE_K: float = BOLTZMANN_EV_K / HARTREE_EV

#: The conductance quantum G0 = 2e²/h in siemens (both spin channels).
#: CODATA 2018.  TBtrans's transmission is per spin channel and its
#: AVTRANS energies are in eV, so a current in amperes is G0 times the
#: integral of T over energy in eV (`engines/transport.md` § 1.1).
CONDUCTANCE_QUANTUM_S: float = 7.748091729e-5

#: 1 Hartree in wavenumbers (cm⁻¹).  CODATA 2018.  The vibrational decks
#: speak wavenumbers; the engines compute in Hartree.
HARTREE_CM1: float = 219474.6313632

#: 1 unified atomic mass unit in electron masses.  CODATA 2018.
AMU_ELECTRON_MASS: float = 1822.888486209

#: cm⁻¹ per sqrt(Hartree / (Bohr²·amu)) -- the frequency conversion for a
#: Hessian mass-weighted in AMU rather than in electron masses.  ≈ 5140.48.
#:
#: **DERIVED, not typed**, because it is exactly the two constants above and a
#: third spelling of the same physics is how they drift apart.  A Hessian in
#: Hartree/Bohr² weighted by amu gives eigenvalues in Hartree/(Bohr²·amu); the
#: electron-mass convention would give true atomic units and use `HARTREE_CM1`
#: directly.  Both are correct; mixing them silently is not, and a vibration
#: deck is where they meet -- PySCF's `harmonic_analysis` weights in amu, so a
#: frozen-atom path weighting in electron masses disagrees with it about mode
#: normalisation by sqrt(AMU_ELECTRON_MASS) and every frozen IR intensity comes
#: out ~1823x too small.
#:
#: (No `math.sqrt`: this module imports nothing at all -- see the header.)
CM1_PER_SQRT_HARTREE_BOHR2_AMU: float = HARTREE_CM1 / (AMU_ELECTRON_MASS ** 0.5)

#: The zero-point mean-square amplitude of a harmonic mode, in the units the
#: spectra file uses: ``<Q²> = ħ/2ω`` with ``Q`` in amu½·Å and the frequency as
#: a wavenumber, so ``Q_zp² = ZERO_POINT_Q2_AMU_ANG2_CM1 / ν̃``.  DERIVED from
#: the two constants the wavenumber conversion above uses plus the Bohr radius -- in atomic units
#: ħ = 1, ``ω`` in Hartree is ``ν̃ / HARTREE_CM1``, mass in m_e, length in Bohr
#: -- so one Bohr and one amu spelling serve both (16.858 amu·Å²·cm⁻¹; H₂ at
#: 4400 cm⁻¹ gives 0.062 amu½·Å, a bond-length r.m.s. of 0.087 Å).
ZERO_POINT_Q2_AMU_ANG2_CM1: float = (HARTREE_CM1 * BOHR_ANGSTROM ** 2
                                     / (2.0 * AMU_ELECTRON_MASS))

#: 1 atomic unit of electric dipole (e·a₀) in Debye.  CODATA 2018.
AU_DIPOLE_DEBYE: float = 2.541746473

#: 1 e·Å in Debye — DERIVED from the atomic-unit value above, so the two
#: dipole spellings cannot drift.
DEBYE_E_ANGSTROM: float = AU_DIPOLE_DEBYE / BOHR_ANGSTROM

#: 1 Hartree/Bohr in eV/Å, **the ASE/NIST value**.  The name carries the
#: convention because there are two: this one, and ``HARTREE_EV /
#: BOHR_ANGSTROM`` = 51.422067476, which differs by 0.36 ppm.  Force numbers
#: and the threshold lines drawn over them must use the SAME one or the line
#: sits in the wrong place, so whichever a call site needs, it names.
HARTREE_BOHR_EV_ANGSTROM_ASE: float = 51.42208619

#: 1 eV/Å² in Hartree/Bohr² -- a force constant's conversion, DERIVED from
#: the two constants it is made of: SIESTA's ``.FC`` speaks eV/Å², a
#: vibration result's force constants Hartree/Bohr² (`engines/vibration.md`
#: § 5.5, § 6.2).  Asked by the SIESTA force-constant reader and its sweep
#: (`parse.engines.siesta_fc`, `spectra.displacement_sweep`) and by the unit
#: table's words (`units`).
EV_PER_ANG2_TO_HARTREE_PER_BOHR2: float = (BOHR_ANGSTROM ** 2) / HARTREE_EV

#: Avogadro's number, per mole.  CODATA 2018 (exact by SI definition).
AVOGADRO: float = 6.02214076e23

#: The elementary charge, in coulombs.  CODATA 2018 (exact by SI
#: definition).
ELEMENTARY_CHARGE_C: float = 1.602176634e-19

#: 1 joule in electronvolt — the reciprocal of the elementary charge in
#: coulombs, which SI fixes exactly.
JOULE_EV: float = 1.0 / ELEMENTARY_CHARGE_C

#: The thermochemical calorie, in joules (exact by definition).
CALORIE_J: float = 4.184

#: 1 kcal/mol in electronvolt — DERIVED from the calorie.
KCAL_MOL_EV: float = 1000.0 * CALORIE_J * JOULE_EV / AVOGADRO

#: The unified atomic mass unit (dalton), in kilograms.  CODATA 2018.
AMU_KG: float = 1.66053906660e-27

#: A HARMONIC MODE'S FORCE CONSTANT per amu of reduced mass and per cm⁻² of
#: wavenumber, in mdyn/Å: ``k = μ ω²`` as Gaussian prints it beside every
#: frequency (`engines/vibration-record.md` § 3).  DERIVED, not typed: the
#: atomic unit of force constant, one hartree per bohr squared, in mdyn/Å (1
#: mdyn/Å = 100 N/m), times the electron masses in an amu over the wavenumbers
#: in a hartree squared -- the same three constants the frequencies are
#: converted by.  ≈ 5.8918e-7.
FORCE_CONSTANT_MDYN_ANG_PER_AMU_CM2: float = (
    HARTREE_EV * ELEMENTARY_CHARGE_C / (BOHR_ANGSTROM * 1e-10) ** 2 / 100.0
    * AMU_ELECTRON_MASS / HARTREE_CM1 ** 2)

#: The debye, in coulomb metres -- DERIVED: the atomic unit of dipole
#: (e times the bohr) over its value in debye, so the three never disagree.
DEBYE_C_M: float = (ELEMENTARY_CHARGE_C * BOHR_ANGSTROM * 1e-10
                    / AU_DIPOLE_DEBYE)

#: The standard atmosphere, in pascals (exact by definition).
ATM_PA: float = 101325.0

#: 1 hertz in electronvolt (Planck's constant in eV·s).  CODATA 2018.
HZ_EV: float = 4.135667696e-15

#: 1 wavenumber (cm⁻¹) in electronvolt — DERIVED from `HARTREE_CM1`, so
#: the two spellings of the same physics cannot drift.
CM1_EV: float = HARTREE_EV / HARTREE_CM1

#: h·c in eV·nm -- a light's photon energy in eV is this over its
#: wavelength in nm: the same hc as `CM1_EV`, per nm rather than per cm.
#: The laser a Raman view is asked at (`spectra.raman`).
HC_EV_NM: float = CM1_EV * 1e7

#: hc/k_B -- kelvin per wavenumber: a mode of ν̃ cm⁻¹ has ħω/k_BT =
#: ν̃ · CM1_KELVIN / T.  DERIVED from the two above, so the Spectrum page,
#: the thermal spread of a mode (`oscillator.thermal_spread_amu12_ang`)
#: and anything else asking the question read one number.
CM1_KELVIN: float = CM1_EV / BOLTZMANN_EV_K

#: The infrared intensity of a mode, in km/mol, per squared dipole
#: derivative in (D/Å)²/amu -- ``N_A / (12 ε₀ c²)``, the orientation average
#: of a freely tumbling molecule: the literature constant Gaussian, ORCA and
#: psi4 use (CODATA 2018 gives 42.25606).  The PySCF deck writes it into its
#: script (`pyscf.vibration_emitters`); a molecule held in one orientation,
#: its field along one direction, takes three times it
#: (`spectra.infrared`, `science/vibrational-optical-response.md` § 2.3).
IR_KM_MOL_PER_D2_A2_AMU: float = 42.2561
