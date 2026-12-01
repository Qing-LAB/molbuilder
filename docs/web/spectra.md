# Spectra — computing and reading a vibrational spectrum

**Role:** contract
**Domain:** web
**Companions:** [`engines/vibration.md`](?doc=engines/vibration.md) — **the
calculation this tab describes and displays**: the road, the parameters, the
two engines' routes, and the result file's contract (what every key is and
where it comes from); [`results.md`](?doc=web/results.md) — the Results-tab shell that
hosts the spectra *presenter*; [`presenters.md`](?doc=web/presenters.md) — the
registry that picks it for a `.spectra.json`; [`molview.md`](?doc=web/molview.md)
— the read-only 3D viewer the standalone tab uses to inspect the input structure;
[`web-api.md`](?doc=web/web-api.md) — the `/api/spectra/*` routes;
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) — the run that
produces the `.spectra.json`.

The compute side hands the description to Task setup: the vibration deck is a
calculation kind of either engine
([`engines/vibration.md`](?doc=engines/vibration.md)), rendered by
`render_deck` through the same gates as an optimization deck and run through
`prep`/`launch`.

The spectra surface computes a **vibrational spectrum** for a molecule —
frequencies and mode shapes, and on PySCF the infrared and Raman strengths
beside them ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.5) — and then shows it as an interactive chart: two stacked
panels of sticks over one frequency axis, a sortable table of the vibrational
modes, and — when you click a peak — a **3D animation of that normal mode**. You reach it two ways, but it is the same code
both times. **A result with no strength computed draws its mode
positions, not a spectrum**: a SIESTA result with no infrared view — one
that states no charges, or whose infrared the door could not give (§ 3.2) —
while no laser is applied for its Raman (§ 3.3), and a run on either engine
with *Compute IR* and *Compute Raman* both off,
draw one line at each mode's
wavenumber — no heights, no
broadening — which is still where a mode is picked for its animation and its
electronic structure, and one sentence says why there are no heights (§ 2,
§ 9b.3).

## 1. Two surfaces, one engine

Everything below is drawn by a single module, `lib/spectra/core.js`. It is
mounted by two different pages, each a thin wrapper:

- **The standalone Spectrum tab** (`/spectrum-calculation`) — the
  *describe* half: inspect a structure, set parameters, and Send the
  description to Task setup (this tab renders no deck — § 5). It shows no
  result; the finished spectrum, or one still being computed, is read on the
  Results tab (§ 7). Its controller is `spectra/viewer.js`.
- **The Results-tab presenter** — the *view-only* half. When you open a
  `*.spectra.json` result on the Results tab, the presenter
  (`lib/inspectors/spectra.js`, registered as **"Spectra results"**) mounts the
  same engine to display it. It never shows the generate-side form.

The two halves share the module (`lib/spectra/core.js`) and nothing at run
time: the tab mounts its describe half, the presenter its viewer half.

```mermaid
flowchart TD
  ENG["lib/spectra/core.js — the whole spectra viewer<br/>form · chart · mode table · excited-state panel · 3D mode animation"]
  TAB["/spectrum-calculation<br/>(spectra/viewer.js — describe and Send; no result)"] --> ENG
  RES["Results tab<br/>(inspectors/spectra.js — view a *.spectra.json)"] --> ENG
  ENG --> API["GET /api/build/schema/common?calculation=vibration&surface=state — the charge and spin; /common?calculation=vibration — the other shared settings; /pyscf and /siesta?calculation=vibration&surface=own — each engine's own<br/>POST /api/build/preflight — the form checked as you edit<br/>POST /api/task-setup/handover — hand the description to Task setup (lib/task-handover.js)<br/>POST /api/spectra/load — read a finished .spectra.json<br/>GET /api/export — its data files and the Raman view<br/>POST /api/spectra/frameset — a mode as a frame set"]
```

## 2. The spectrum chart

The chart is the sealed module `lib/spectrumchart/` — one importable `mount`,
one file naming Plotly, a click that leaves as an event and returns as an
instruction — whose contract is [`spectrumchart.md`](?doc=web/spectrumchart.md);
the spectra viewer imports it (`lib/spectra/core.js`, on the Results tab).
What this section describes is the tab's half.


The chart plots **frequency (cm⁻¹) on a shared x-axis against every channel the
run computed** — one stacked panel each, its own y-axis on the left, one
vertical stick per vibrational mode. A slider
broadens each stick into a smooth **Lorentzian** peak (a single FWHM control,
default 20 cm⁻¹) so overlapping modes read as one band — the broadened envelope
is drawn over the sticks.

Below the sticks, **a rug of ticks carries every mode**, coloured by whether it
is active in one channel, both, or neither; a mode dark to **both** techniques
also gets a dotted line across the full height of every panel, because being
invisible to spectroscopy is not the same as not vibrating. A **display floor**
hides bands below a percentage of the strongest peak *in each channel* — the
rug is never filtered. The chart's own contract is
[`spectrumchart.md`](?doc=web/spectrumchart.md).

**Picking a mode does not mean hitting the line.** Each mode carries an invisible
band, as wide as the broadening you set (with a floor of 8 cm⁻¹ so bare sticks
stay reachable), and a click anywhere inside it selects that mode. Bands
overlap where modes crowd, and a click takes the nearest mode; no band is
narrower than 8 pixels on screen (`spectrumchart.md` § 6.3). Two modes at the same
frequency (BDT's 31 and 32 are 0.011 cm⁻¹ apart) cannot be separated this way;
that is what the table is for.

Two special cases are worth knowing:

- **Imaginary modes** (a negative frequency — a sign the geometry is a saddle
  point, not a true minimum) are drawn in **red at their negative frequency**, so
  a bad optimization is visible at a glance.
- **No strengths, mode positions** *(user, 2026-09-28: "there should be no
  width or spectrum for siesta result. it is just mode of frequency, and
  animation of the mode"; and, the same day: "we can still have the modes
  ploted as one straight bar in a wave-number plot. this visualization can be
  useful in selecting different modes for showing animation and electronic
  structure, just like the pyscf case the only differene is that there is no
  'peak fitting with lorentz shape or peak height', just bar/line to show
  where the mode is")*. A result in which no mode carries a strength draws
  **one line of one height at each mode's wavenumber** under the heading
  *Mode positions* — no broadened curve, no height scale, and **no width or
  display-floor control**, since there is no height for either to act on
  ([`spectrumchart.md`](?doc=web/spectrumchart.md) § 6.2). A click on a line
  picks the mode exactly as on a spectrum. One sentence above the lines says
  which of four cases it is, read from the result's own record on both
  engines: **the run asked for none** (its infrared not asked — the load
  door's `infrared_asked`, one reading of the result's own facts
  ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.11
  § 8) — and `phase_raman` *not requested*: *Compute IR* and *Compute
  Raman* off); **a strength
  waits for you, or says why it is not there** (a SIESTA result, whose
  strengths are derived when the page asks, or any result asked for an
  infrared that carries none, its phase ended — its infrared, *no infrared
  was requested in this run* where the run asked for none, *the infrared asked of the run's charges could not be
  given (why: in the bar above the chart)* where the door refused it, *the
  result carries no infrared (why: above the chart)* where it carries
  none, the bar's line saying why in the door's words,
  else *no real mode has an infrared strength*; its Raman, where its
  optical calls ran, *type the laser's wavelength — the strength
  depends on it (in the bar above the chart)*, or the door's reason where
  it refused the laser — the bar's line's words — or, with a laser applied
  and no picked mode's sides both done yet, *no picked mode has both of its
  sides done yet*, or, where Raman was asked over a range that kept no mode,
  *no mode lay in the range Raman was asked for (the Methods paragraph says
  which)*; each part *not requested* where the run did not ask
  for it -- the infrared's by the door's one reading, `infrared_asked`,
  Raman's by its phase); **they are still being
  computed** (a phase still to finish, § 7 — the spectrum drawn the moment
  a strength lands); or **the run asked and recorded none** (its log says
  why). No curve is drawn over mode positions: lines of one height under a
  broadened curve would read as an intensity spectrum wherever modes crowd.

### 2.1 The bar above the chart — what the strengths are computed and judged with *(the user, 2026-10-28)*

A strength derived when the page asks — a SIESTA result's infrared from its
charges (§ 3.2), its Raman at a laser (§ 3.3), a held PySCF result's infrared
along a direction (§ 3.2) — is computed with choices the person makes, each
channel's mark (§ 3) is judged at a share the person sets, and those choices
sit in **one bar at the top of the spectrum section**, above
the chart's width and floor controls:

- **Light along** — x, y, z or a vector (§ 3.2), where the infrared has a
  direction to ask: a held result whose infrared is its charges' or its
  stored dipole change;
- **Charges** — Hirshfeld or Voronoi (§ 3.2), where the infrared is the
  charges';
- **Laser wavelength (nm)** and **Electronic broadening (eV)** (§ 3.3), where
  the Raman is SIESTA's optical calls;
- **Active above … of the strongest** — the share of the strongest real
  mode's strength a mode is called active above, wherever a mark is drawn:
  a computed channel — either of a PySCF result's (`results.bands`),
  SIESTA's infrared view (§ 3.2), and SIESTA's optical calls, from the
  start, for its Raman view's marks once a laser is applied (§ 3.3)
  *(the user, 2026-11-30: "When reading results (Recommended)"; "Yes, mark
  each column (Recommended)")*. Empty, the door's default, which the box
  shows greyed — served with the page's constants
  (`constants.default_activity_share`), never a share typed before; typed, a
  share, sent as `activity_share` — what a share may be, its default and its
  reader are [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6. Its answer is the marks: each IR and Raman cell's *inactive* and
  the CSV's mark columns (§ 3), the ‡ note's cut (§ 3.3), and the rug's
  colours — the classes the load door serves at the share applied
  ([`web-api.md`](?doc=web/web-api.md)'s load row);
- **Update**;

and **one line under them**, saying what waits and what the door said, each
part naming its view: *changed — Update to show it*; *Infrared not given:*
and the door's reason; *Raman:* and the Raman's words of § 3.3 — the laser
asked for, *not given:* and the door's reason, or the run's own broadening.

A control shows only where the result has its choice; a result with none
shows no bar. **A change asks nothing until *Update***: the line says
*changed — Update to show it*, the button is enabled only while
the bar differs from the choices shown, and the chart, the table, its notes,
the run summary and the Methods paragraph keep showing the view they name.
*Update* reads the bar — a value the door's rule refuses (a vector of
zeros, a wavelength that is no positive number, a share the share's rule
refuses, § 6.6 of the vibration contract) is said on the line and nothing is
asked — then asks the load door again with the bar's choices
(§ 6) **under the page busy fence** ([`ui-contract.md`](?doc=web/ui-contract.md)
§ 10): the whole window covered, the reason *Updating the spectrum…*, and
Cancel aborting the ask, the view on screen kept as it was. The answer
redraws the strengths — the chart, the table, the notes, the summary, the
Methods paragraph — and nothing else, the file being the same; a view the
result could not give is said on the line, in the door's words. The choices
are committed when the answer lands: Cancelled, or answered with a refusal
of the whole ask, the bar still reads *changed*, and nothing it holds is
asked by a later load.

**The choices *Update* applied are what every later load asks**: the
2-second follow of a running result (§ 7) never takes the fence and asks
with them, never with a change not yet applied, and they are what is
remembered (§ 7). The animation's temperature (§ 4.1) is not in the bar: it
shapes the animation, not a strength, and asks as it changes.

## 3. The views of one mode

Under the chart sit **tabs — Modes table and Electronic structure, the
selected mode's views, and Thermochemistry, the whole run's** (once the result
carries its grid) — and **beside the chart and the tabs, in a column of its
own, the mode's animation** (§ 4), held at the top of the pane while the page
scrolls, so the mode picked — from a stick or a row — stays in view
*(the user, 2026-11-19: "always keep the vibrationview visible somehow in a
nicer layout such that it is easy to see when we pick from list/plot
different modes")*. The column is there once a mode can be shown — a run
followed before its frequencies land keeps the whole width — and its end (the
help, when open) is reached with the end of the page. A card too narrow for
two columns stacks the animation between the chart and the tabs; from there to a wide one, the modes table
scrolls sideways inside its own box when its columns do not fit.

**Selecting a mode never switches tab.** Every view updates underneath and you
stay where you were looking. A chart in a tab takes its size from its box, and
a box in a hidden tab has none — so a chart sees its box come back by itself
when its tab opens ([`results.md`](?doc=web/results.md) § 2.5, *one Plotly
box*).

The **Modes table** is a table of every vibrational mode — its number,
frequency, Raman activity, IR intensity, whether it is imaginary, and whether
the per-mode orbital check reached it (*ES?*) — that you can **sort and
filter**, export to CSV, and click a row to select a mode — each column's
header a button that sorts by it, and the modes one list of choices: one tab
stop, the arrows moving, Enter selecting the mode
*([`ui-contract.md`](?doc=web/ui-contract.md) § 4.1)*. Four more columns
give that check's numbers, each the load door's: the HOMO, the LUMO and the
gap at the equilibrium, and the gap's shift over the mode's state (§ 3.1) —
`—` where the probe's marks leave it out. **A column whose number needs its method said is
named short, with a mark, and the mark's note sits under the table** *(the
user, 2026-10-28: "the table can have their column name simple and easy to
understand with a '*' and then notefoot at the bottom to explain the methods
to get them and what the really mean")*: the infrared *IR\**, the charge a
mode moves *Charge moved†* (§ 3.2), SIESTA's Raman at a laser *Raman
strength‡* and its static value *Raman strength, static§* (§ 3.3). Each note
says what the number is, how it was computed, and the view it was computed
for, in the view's own words; a note shows while its column carries a view's
numbers. The notes are part of the table — always visible, never a tooltip —
and the CSV export keeps its full column names (§ 3.2), which scripts read.
**Each channel's mark beside its number** *(the user, 2026-11-30: "i
thought we have explicit active marks on IR and Raman, it is never an
overall verdict"; "Yes, mark each column (Recommended)")*: an IR or Raman
cell whose channel's mark is false reads its number and *inactive* after it,
the number never hidden or rounded away — every number a mark stands beside
in the words the load door serves beside it (`<key>_words`, which
[`web-api.md`](?doc=web/web-api.md)'s load row names — exactly three
significant figures, the user, 2026-11-30: "True three figures"), in the
cell and in the filter, which matches the mark's word too; a true mark, or
none, no word. The mark is the
load door's for what the cell shows — a view's where one is shown (the
infrared view's `ir_active`, § 3.2; the Raman view's `raman_active`, § 3.3),
else the mode's own as served at the share applied (`ir_active`,
`raman_active`, PySCF's; [`engines/vibration.md`](?doc=engines/vibration.md)
§ 6.6) — the page judges nothing. The CSV writes each number a mark stands
beside as served, unrounded — a value is a value — and its channel's mark
beside it, `true`, `false` or empty where none was given, its column named
as the channel's — a view's words where a view is shown (§ 3.2, § 3.3) —
and the share it was taken at: `ir_active_share_0.0001` and
`raman_active_share_0.0001` on PySCF. **The columns follow what the run asked and what its
route computes, never its data** — the infrared's asked as the load door
answers it (`infrared_asked`), for the column, the CSV, the sentence and
the summary alike (for a result this release writes, a SIESTA run asked
for its infrared states its charges, § 3.2, § 9b.3). A column for a
strength the run asked for
stays in the header and its cells fill in as the numbers land; one the run
did not ask for (*Compute IR*, *Compute Raman* off, on either engine) or its
route cannot compute — the four orbital columns on SIESTA, its Raman where
it was asked and no optical call ran — is not shown, nor exported to CSV
(§ 9b.3).

### 3.1 The level diagram — and why it has to zoom

On the Electronic structure tab, a selected mode the probe ran on draws a **molecular
orbital correlation diagram**: the same levels at the nodes of the mode's
state the probe computed at ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 6.11 § 4) — three by default, $-\sqrt3\,\sigma$, $0$ and $+\sqrt3\,\sigma$ at
the probe's temperature — with **every orbital joined across them**, so the eye
follows one level rather than comparing separate stacks of dashes. **The
horizontal axis is the coordinate**, $Q$ in amu^½·Å, each stack at its node's
own value, so five or seven nodes stand where they are along the mode.

```
        E ▲     ─────  ╲___  ─────      each dash is one orbital, at one node
          │                              the joins are the same orbital, moving
          │     ═════ ═════ ═════   ← LUMO
          │
          │     ═════ ═════ ═════   ← HOMO
          │     ─────  ___╱  ─────
          └──────  −q₁    0    +q₁  ─► Q (amu^½·Å)
```

**Zoom is not a convenience here, it is the point.** The shifts this panel exists
to show are *small* against the span of the window's levels — a shift of
0.1 meV under an 11 eV span is a fraction of a pixel at full scale. So the
figure opens on the whole picture and then **scroll to zoom the energy axis,
drag to pan, double-click to fit** — the zoom kept while a run being followed
brings more of the result, another mode or a load opening on the whole
picture again. The energy axis is free; the horizontal axis is locked to the
nodes, which are all the geometries there are.

It is drawn by **Plotly**, the same library as the spectrum above it: zoom,
pan, a reset and a hover readout are the library's, not written again beside
it. Plotly takes colours as values rather
than inheriting CSS, so the diagram takes its colours (`_esTheme` in
`lib/spectra/core.js` — the HOMO and the LUMO the series palette's first and
second, the thermochemistry's curves and bars in its order) from the one chart
theme, `lib/plot-theme.js`, which
reads the tokens off the document and hands them over — the tokens stay the one
source of truth for every chart ([`results.md`](?doc=web/results.md) § 2.5,
*one Plotly theme*).

Beside the diagram sits a **panel of numbers**, grouped by the question each
answers — where the levels sit (the HOMO, the LUMO and the gap at the
equilibrium), how they move over the state (the HOMO's and the LUMO's average
shift and the gap's), and how strongly the mode couples (each frontier
level's slope, $g_\nu$ and Huang–Rhys factor, and the mode's harmonicity) —
**each number the load door's** (`/api/spectra/load` serves each probed mode's
`probe`, `vibration.Probe.to_wire`): the page converts Hartree to eV for
display and computes nothing else. A number the probe's marks leave out is
`—`, the mark said beside the level's name in every row of it — *HOMO
(reordered)*, *HOMO shift (reordered)*, *Gap shift (HOMO reordered)* — and on
the level's line in the diagram, its name and hover; what the probe says of
itself — a failed node,
an imaginary mode probed at $|\omega|$'s width, the largest move at the outer
nodes, the largest straight-line stretch of a bond against that bond's
zero-point width and, where it exceeds it, that the nodes leave the harmonic
picture there ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 4.1) — is said under the numbers, wrapped to the column the number rows
set, so the diagram beside them keeps the width it stays readable at. The
header states the probe's
temperature and its nodes, the input every number depends on. The modes
table's frontier columns — HOMO, LUMO, gap and the gap's shift over the
state — the CSV and the filter read the same served values.

**A third, run-level tab: Thermochemistry**. Beside the
two per-mode views sits a tab that appears when the results carry a
`thermo` block ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.7):
the headline numbers with the regime sentence, curves over the deck's
temperature grid, and the decomposition bar at the headline temperature. The
**deck computes, the viewer draws, and the viewer derives nothing**: the
electronic reference is the file's own equilibrium energy — PySCF's SCF
energy; SIESTA's route carries none, and its numbers are vibrational
contributions alone ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 4.7). **The labels follow the regime**:

| `thermo.regime` | the headline | the curves | the bar |
|---|---|---|---|
| `rrho` — PySCF, nothing held | $T$, $P$, ZPE, $H - E_{\mathrm{elec}}$, $S$, $G - E_{\mathrm{elec}}$ (kcal/mol), *full RRHO* | $H - E_{\mathrm{elec}}$, $G - E_{\mathrm{elec}}$, $T\,S$ | ZPE · $U_{\mathrm{vib}}$ · translation + rotation + $pV$ · $-T\,S$ · $G - E_{\mathrm{elec}}$ |
| `vibrational-only` — atoms held, and every SIESTA result | $T$, ZPE, $\mathrm{ZPE} + U_{\mathrm{vib}}$, $S_{\mathrm{vib}}$, $F_{\mathrm{vib}}$, *vibrational contributions only* — no pressure, which enters only the gas-phase translation | $\mathrm{ZPE} + U_{\mathrm{vib}}$, $F_{\mathrm{vib}} = \mathrm{ZPE} + U_{\mathrm{vib}} - T\,S_{\mathrm{vib}}$, $T\,S_{\mathrm{vib}}$ | ZPE · $U_{\mathrm{vib}}$ · $-T\,S_{\mathrm{vib}}$ · $F_{\mathrm{vib}}$ |

The writer's own `thermo.note` says what the numbers are good for and where
they stop, beside them. The viewer recovers nothing from the grid: a $k_BT$
the vibrational sums do not contain would shift both regimes' curves and keep
a bar from summing to its total; no pressure is printed over results no
pressure entered. The phase indicator has a **Relaxation** dot (off
`phase_relaxation`) and an **Infrared** dot (off `phase_ir`); it shows no dot for a
strength or the probe the run did not ask for, by its own record on either
engine — `not requested`: *Compute IR* or *Compute Raman* off, the probe at
`skip` or on SIESTA; the **Relaxation** dot shows always, *not requested*
where the structure was stated relaxed; the thermo tab stays hidden until the
run's thermochemistry is in the file.

### 3.2 The infrared of a SIESTA result — the free atoms'

A SIESTA result whose force-constant run printed its charges (`partial_charges`,
[`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ②) carries what
its infrared is made of: every atom's charge at every step. **The infrared
is the free atoms'** — the atoms the vibration moved, the system the person
declared by what they freed; the held atoms are not in it *(the user,
2026-10-28: "whatever is free is the whole thing that we're trying to
calculate … whatever is fixed … is not taking into consideration")*. No set
of atoms is chosen anywhere — not on the page, not at the load door, not in a
script. For a free molecule, nothing held, the free atoms are the molecule.
What another set of atoms would give is measured, for information, in
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 2.5; how the strength is derived, its § 2.

**It is shown when the result opens**: the load door derives it with every
load, at the choices the bar applied (§ 2.1) — before any is applied, light
along z and Hirshfeld charges. The two are the person's, made in the bar:

- **Light along** — x, y, z or *a vector…*: the direction of the light's
  field, z until the person picks another *(the user, 2026-10-24: "allow
  setting polarization direction of light with a vector, default to z
  direction")*. A vector is three numbers in three boxes, of which only the
  direction counts — the door normalises it, and three numbers not all zero
  is the one rule (`spectra.infrared.read_ask`); typed otherwise, *Update*
  says so on the bar's line and asks nothing. Any direction costs nothing
  more: the run gives each mode's dipole change whole, and a direction is a
  dot product with it. The direction is named in every note and the
  summary, a vector by its normalised components (*along (0.707, 0.707,
  0)*). **A result that holds no atom has no direction to ask**: its
  molecule is free and tumbles, so its strength is the orientation average
  (the method's § 2.3) — *Light along* is not shown, and the view is named
  *averaged over orientations* (`infrared_orientation` `free`);
- **Charges: Hirshfeld | Voronoi** — the partition *(user, 2026-10-24: "both
  on"; "default to hirshfeld")*, **Hirshfeld** unless the person picks
  Voronoi, and **under the table, always visible, the explanation** — the
  last of the table's notes (§ 3), not a tooltip:

  > **Charges** — the infrared comes from the electric charge on each atom.
  > The calculation gives the electrons spread over the whole structure, not
  > atom by atom, so they have to be split among the atoms by a rule;
  > Hirshfeld and Voronoi are two such rules, and they give different
  > numbers. Hirshfeld is the default because its split changes smoothly as
  > the atoms move, which the calculation needs. *More — the method, § 1a.*

  its last words a link to
  [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 1a, where the two are explained in full.

The door answers `infrared` — per mode the strength along the direction,
$A(\hat e)$ in km/mol, its mark at the share applied (`ir_active`, § 2.1),
and the charge the mode moves into or out of the free atoms, and the view's
`cut`, the line its marks were drawn at — from the one door
`spectra.infrared.infrared_view_of` ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 5.10 ②). **The page computes nothing**:
the modes table shows both in their columns, the chart's infrared lane draws
the strengths (§ 2), and the CSV export follows the table. **A view is named
one way everywhere** — the free atoms with their count, the direction, the
partition, in that order (*the free atoms (20), along z, Hirshfeld*): the
infrared column *IR\* (km/mol)* and the charge column *Charge moved†
(e/(√amu·Å))*, each named in full by its note under the table (§ 3) —

> \* **IR** — how strongly this vibration absorbs infrared light polarized
> along z. It is the square of how much the free atoms' (20) dipole along z
> changes as the vibration moves them, the dipole built from each free
> atom's Hirshfeld charge. Held atoms are not counted. Zero means light
> along z does not see this vibration.
>
> † **Charge moved** — how much electric charge the free atoms gain or lose
> as this vibration moves them, per unit of vibration (Hirshfeld charges).
> Positive: they lose electrons. Negative: they gain electrons.

— for a free molecule *infrared light, averaged over all directions, as for
a freely tumbling molecule*, and no held atoms to name; the run summary *from the run's charges — the free atoms (20),
along z, Hirshfeld*; the CSV's columns `ir_km_mol_along_z_hirshfeld`
(`ir_km_mol_averaged_hirshfeld` for a free molecule; `ir_km_mol_along_z`
for a held PySCF result's, below), its mark's
`ir_active_along_z_hirshfeld_share_0.0001` (§ 3) and
`charge_moved_e_per_amu12_ang_hirshfeld`; and the Methods paragraph's
sentence, which names the free atoms and adds how the molecule meets the
light — held, in one orientation, three times the orientation average a
free molecule's infrared reports; or free, that average itself
(`spectra.methods.with_infrared_view`). The chart's lane names the quantity,
*IR absorption*: its lanes are declared when it is drawn, and the column's
note names the view. A lane the load door answers holds no band — its
strongest real value at or below the infrared band floor, every value
residue, as for a dipole the direction cannot see — draws no band and says
the rule's word, *no band* (the view's `band`, § 3.3; `spectrumchart.md`;
`engines/vibration.md` § 6.6): the page judges no floor, and no mode is
ranked;
the rug's colours are § 2.1's, the view's marks its cells' (§ 3). The two
choices are remembered with the other view preferences (§ 7) and sent with
every load — the first load of a page included, once the remembered choices
are read: a result that cannot answer them — a partition it does not
state — loads all the same, the door's reason on the bar's line; an ask
that is no ask at all — another key, a value of another kind, a direction or
a partition the door does not know — is refused (§ 6). A remembered choice is
restored only where its control holds it (§ 7), so a stored value the door
would refuse never reaches it. A SIESTA result that states no charges
shows no infrared choice, and one line in the bar's place says why, in the
door's words from the result's own facts (`infrared_absent`,
`spectra.infrared.no_charges_reason`): the run has not computed its
infrared yet; *Compute IR* was off; or the run recorded none, its log saying
why. The run
summary's infrared line says the same case: *not requested* only where the
run asked for none.

**A PySCF result's infrared is its own** — the whole system's dipole change,
every atom's, the held ones' included, computed by PySCF
(`engines/vibration.md` § 4.6) — and the same held-or-free rule decides its
column *(the user, 2026-10-24)*: nothing held, the file's
`ir_intensity_km_mol`, the orientation average, as before, and no
direction to choose — the bar's share its one control (§ 2.1);
atoms held, *Light along* in the bar — no partition; the bar's other
controls, § 2.1 — and the column
the strength along that direction, from the vector the file keeps
(`dipole_derivative_d_per_ang_amu12`), named *IR\* (km/mol)*, its
note saying it plainly:

> \* **IR** — how strongly this vibration absorbs infrared light polarized
> along z. It is the square of how much the whole system's dipole along z
> changes as the vibration moves it, held atoms included, as PySCF computes
> it. Zero means light along z does not see this vibration.

### 3.3 The Raman of a SIESTA result, at a laser

A SIESTA result whose Raman route is `optical` — its optical calls ran
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.11 § 10) — offers
two boxes in the bar above the chart (§ 2.1):

- **Laser wavelength (nm)** — empty until the person types one, with 532,
  633 and 785 nm offered: the strength depends on the laser, so no number is
  shown before one is applied, and the Raman lane says *type the laser's
  wavelength — the strength depends on it*;
- **Electronic broadening (eV)** — the width the absorption spectrum is
  smoothed to before the polarizability is taken: empty for the run's own
  (`Optical.Broaden`), which the bar's line says once a view is
  shown — *the run's own broadening: 0.0272114 eV*, six significant digits
  rounded up, so that typed back it is never narrower — and refused below
  it. It is not the chart's *Lorentzian FWHM (cm⁻¹)*, the lines' width on
  the frequency axis.

A box holds a positive number or nothing; typed otherwise, *Update* says so
on the bar's line and nothing is asked.

*Update* asks the load door again with the two (§ 2.1, § 6), and the door answers
`raman` from `spectra.raman.raman_view`. **The page computes nothing**: the
modes table's Raman column shows $R(\hat e)$ at the laser, *Raman strength‡
(Å⁴/amu)*, with the static value beside it, *Raman strength, static§
(Å⁴/amu)*, their notes under the table (§ 3) naming the view — the static
one the width, not the laser, since it reads the smoothed spectrum and no
laser; for example, on the road's CO₂ at its 150 Ry mesh (what that run
measured, [the method, § 3.2b](?doc=science/vibrational-optical-response.md)):

> ‡ **Raman strength** — how strongly this vibration scatters laser light of
> 633 nm polarized along z. It is the square of how much the structure's
> polarizability along z changes as the vibration moves it, from SIESTA's
> optical calculation with the atoms pushed slightly each way — by the
> force-constant displacement, 0.02117 Å for each mode's most-moving atom —
> the absorption spectrum smoothed by 0.0272114 eV. Raman-active above
> 0.00448 Å⁴/amu, a ten-thousandth of the strongest; the widest gap among the
> strengths, 2.3 decades, between 44.8 and 0.231 Å⁴/amu, has its middle above
> a thousandth of the strongest — too high to be taken as the line between
> bands and leftovers — a mode below the cut reads inactive beside its
> number.
>
> § **Raman strength, static** — the same, in the limit of zero light
> frequency, so it does not depend on the laser (absorption spectrum
> smoothed by 0.0272114 eV). When this limit is meaningful:
> [the method, § 3.1](?doc=science/vibrational-optical-response.md).

**Each mode's verdict, and the cut** *(the user, 2026-11-22)* — the load
door's, from the view
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.11 § 10): the
*Raman strength‡* cell carries the view's mark as § 3 draws every mark —
a value is a value: each number of a view, the static one too, in the words
the door serves beside it (`strength_static_a4_amu_words` beside the
laser's); one with no verdict — a side not done, or no real mode's strength
to judge by — no word; the static column takes no verdict. The verdicts are taken at the share the bar applied —
*Active above … of the strongest* (§ 2.1) — which the cut's words name. The ‡ note ends with the cut, in the door's words
(`cut.words`) — the line, a share of the strongest, and the widest gap among
the strengths beside it, or why there is no band or no line — and, where a
cut was drawn, *a mode below the cut reads inactive beside its number*; so
a step that brought the leftovers near the bands shows as a
narrow gap, or, as on the road's CO₂ at its 150 Ry mesh, a widest gap whose
middle lies too high to be taken as the line between bands and leftovers
([the method, § 3.2b](?doc=science/vibrational-optical-response.md)).
The note names the step the strengths were taken with. The table's CSV
writes a view's numbers unrounded, as served, and adds its mark column
(§ 3), `raman_active_along_z_633nm_0.0272114eV_share_0.0001`, and
`raman_largest_move_ang`, how far each mode's frames
pushed its most-moving atom. The chart's rug is § 2.1's, so the verdict is
the table's and the note's. A picked mode whose two sides are
not both done reads its state in both cells, the laser's and the static
one — `not ended` or `failed` — the reason on hover (*the +δQ side not ended*); a mode no call was made
for, `—`. The table's CSV names the
two columns the same way, `raman_strength_a4_amu_along_z_633nm_0.0272114eV`
and `raman_strength_static_a4_amu_along_z_0.0272114eV` — a PySCF result's
stays `raman_activity_a4_amu`. The chart's lane, named *Raman* for both
engines, draws those
strengths with the chart's own line width, and a lane whose values hold no
band says the rule's word for why — `no band`, `no real strength` — as the
load door answers it for what the lane draws: the view's `band`, else the
file's own channel's (`results.bands`); the page judges no floor. The run
summary's Raman line names the step in its one wording, the load door's
`raman_step_words` (`spectra.raman.step_words_of`), a view shown or not:
before a laser *SIESTA's optical calculation at ±δQ along each picked mode,
pushed by the force-constant displacement, 0.02117 Å for each mode's
most-moving atom — type the laser's wavelength — the strength depends on
it*, or *…pushed by half of each mode's zero-point width — …*; with a view
*…pushed by … ; at 633 nm, broadened to … eV (the run's … eV); ⟨the cut's
words⟩*. The note's step and cut are the door's words as served, the page
composing the sentence around them. A PySCF result's column stays its
*Raman activity*, the stored tumbling-molecule number — the two quantities
never share a name. **Every Raman gate reads the result's own record**,
on both engines: whether Raman was asked by `phase_raman` — *not requested*
is a run that never asked — and which way it was computed by `raman_route`,
`optical` SIESTA's: the phase dots, *all phases complete*, the table's
columns, the running phrase. A PySCF run still sweeping states `raman_route`
`none` until its sweep ends and its phase `running`, so it reads as asked
(`engines/vibration.md` § 5.11 § 8). While no view
is shown, the chart's Raman lane and the bar's line say the same
words: *type the laser's wavelength — the strength depends on it*, or *not
given:* and the door's reason where it refused the ask (`spectrumchart.md`
§ 8.3, `setAbsentWords`). **The Methods paragraph** gains the view's sentence at load —
the route, $\hat e$, the step each mode was pushed by (the view's step words),
the laser, the width, *independent states, no local field*, and each mode's
verdict taken against the strongest real mode's strength, in the cut's words
— its citation among the result's keys (§ 9b.3). The laser and
the width are remembered with the other view preferences (§ 7).

**Export** — the calculation's one Export bar
([`model/datafiles.md`](?doc=model/datafiles.md) § 5a), in the Results
tab's top line ([`web/results.md`](?doc=web/results.md) § 1.1) — *NetCDF* ·
*CSV*: the
calculation's vibration data files and, when a laser is applied, the Raman
view on screen, as this viewer hands it to the Export (`ctx.exportAsks`,
[`presenters.md`](?doc=web/presenters.md) § 2; what is in it, § 5.11 § 10
of the vibration contract); beside the buttons the server's sentence — the
view not in it, where no laser is applied — or a refusal in its words. The
table's own *CSV* of the rows on screen stays as it is.

## 4. Clicking a mode — the 3D animation

Click a stick in the chart or a row in the table, and that **normal mode
animates in 3D** in the column beside them (§ 3): the atoms oscillate along the mode's displacement vectors so you can see
which bonds stretch or bend. This 3D box is **not** MolView — it's the concealed
**VibrationView** module ([`vibrationview.md`](?doc=web/vibrationview.md)), a
self-contained viewer built for exactly this one job (it owns the oscillation loop
and greys out frozen atoms).

> Two different 3D viewers, on two tabs: the Spectrum calculation tab's
> inspect card is a read-only *MolView* showing the input structure (§ 5); the
> Results tab's mode box is *VibrationView* showing an animated eigenvector.
> Different modules, different jobs.

**The mode box belongs to one result.** It is built the first time a mode is
shown and kept while the result is on screen — while you move between its
modes, and while a run being followed brings more of it, so the camera stays
where you put it and an export running goes on; a load gives it its structure
afresh, refitted. A mode it cannot
show — its motion does not fit the structure on screen — is said in words
under it, where the swing line would be. Putting the panel away releases it,
so opening and closing spectra any number of times leaves on the page what one
open and close left ([`vibrationview.md`](?doc=web/vibrationview.md) § 8). That
includes a box still being built when the panel goes. Building it is
asynchronous, so a box that arrives after the panel has gone (its state machine
back at `IDLE`, [`results.md`](?doc=web/results.md) § 4.2) is released as it
arrives and never kept.

### 4.1 How big to draw the motion — and why the choice is not cosmetic

The eigenvector fixes the **shape** of the motion: which atoms move, in which
direction, and how far *relative to each other*. It does not fix the **size**.
An eigenvector's overall scale is arbitrary until something sets it, so the
animation is always a shape multiplied by a number — and where that number comes
from is the whole of this control.

```
   what the diagonalisation gives        what you choose
   ─────────────────────────────         ───────────────
   direction, and relative size     ×    absolute size    =   the animation
```

**Three answers, and only two of them are physics.**

#### exaggerated — a drawing convention

The eigenvector is rescaled so its largest absolute Cartesian component is 1
(`eigenvector_display`, dimensionless — `engines/vibration.md` § 6.3), and
the slider states how many ångström that largest component swings. The default **0.15 Å** is roughly a tenth of a bond
length: visible without looking dislocated.

This is a **visualisation choice and not a result.** Jmol, Avogadro and GaussView
all exaggerate mode animations, for the reason given below — genuine amplitudes
are too small to read on screen. It is the default here because the first
question a user asks of a mode is "which atoms move", and that is a question
about shape.

#### physical, zero-point — the molecule at absolute zero

A quantum harmonic oscillator cannot be at rest. Localising a particle in a
potential well costs kinetic energy, so the lowest state of every mode sits
$\tfrac12\hbar\omega$ above the minimum, and the nuclei retain a spread even at $T = 0$. That spread
is the **zero-point amplitude**:

$$
\langle Q^2\rangle = \hbar/2\omega ,
\qquad
Q_{\mathrm{rms}} = \sqrt{\hbar/2\omega}
$$

where **$Q$** is the mass-weighted normal coordinate. In the units a spectroscopist
works in — a wavenumber $\tilde\nu$ in cm⁻¹, since $\omega = 2\pi c\tilde\nu$ — this evaluates to

$$
Q_{\mathrm{rms}} = 4.106 \big/ \sqrt{\tilde\nu\,[\mathrm{cm^{-1}}]}
\qquad \text{in } \sqrt{\mathrm{amu}}\cdot\text{Å}
$$

**The tab does not compute this number.** Every mode in the file carries it
as `zero_point_amplitude_amu12_ang`, derived from the one constant in
`constants.py` by the one function both engines write it with, and checked on
read ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.3, § 6.6); the
animation reads it. The thermal factor
below is served the same way: the load door derives each mode's
`thermal_spread_amu12_ang` at the temperature the tab sends with its ask
(`temperature_k`, the request's), from the one function
(`vibration.thermal_spread_of`); when the number in the box changes, the
tab asks the door again and takes what it says. The tab holds no constant and
computes neither size.

and the Cartesian displacement of atom $i$ is $Q_{\mathrm{rms}}\times L_i$, with **$L$** the
Cartesian eigenvector normalised so $\sum_i m_i\lvert L_i\rvert^2 = 1$ (`eigenvector_canonical`, in amu$^{-1/2}$).
The mass carried in that normalisation is what makes the amplitude **atom-specific**:
a heavier nucleus in the same mode moves as $1/\sqrt{m}$.

Two consequences, both visible in the animation:

| $\tilde\nu$ | H (1 amu) | C (12) | Au (197) |
|---|---|---|---|
| 100 cm⁻¹ — a torsion | 0.41 Å | 0.12 Å | 0.029 Å |
| 1000 cm⁻¹ — a ring breath | 0.13 Å | 0.037 Å | 0.0093 Å |
| 3000 cm⁻¹ — a C–H stretch | 0.075 Å | 0.022 Å | 0.0053 Å |

*(the swing of an atom carrying the entire mode; a real mode distributes it, so
per-atom values are smaller)*

**Stiffer bonds move less** — amplitude falls as $1/\sqrt{\tilde\nu}$, so a C–H stretch moves about a
fifth as far as a torsion. **Heavier atoms move less** — as $1/\sqrt{m}$, so gold barely moves in a mode a
hydrogen dominates. Both are why an honest animation of a stretching mode looks
almost still, and why the exaggerated default exists.

#### physical, thermal — the same thing at a temperature

Above absolute zero the excited vibrational states are populated too, and the
thermal average over them raises the mean-square displacement by the factor
$\coth(\hbar\omega/2k_BT)$ — the thermal distribution of one mode,
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2.
The amplitude therefore grows by **$\sqrt{\coth(x)}$**, $x = \hbar\omega/2k_BT$. As $T \to 0$,
$\coth \to 1$ and this becomes the zero-point expression exactly — the two are one
formula, not two, which is the check that the limit is right.

**The useful question is which modes it changes.** One wavenumber is worth
**1.44 K**, so room temperature is only $k_BT \approx 207\ \mathrm{cm^{-1}}$. A mode much stiffer
than that has $\hbar\omega \gg k_BT$, sits in its ground state whatever the temperature, and
is said to be **frozen out**. At 298 K, as a multiple of the zero-point swing:

| $\tilde\nu$ (cm⁻¹) | 50 | 100 | 300 | 1000 | 3000 |
|---|---|---|---|---|---|
| ×  zero-point | 2.9 | 2.1 | 1.27 | 1.01 | 1.00 |
| at 500 K | 3.7 | 2.6 | 1.57 | 1.06 | 1.00 |

So temperature is worth setting for **soft modes** — torsions, librations,
metal–ligand bends, lattice modes — and is invisible on a C–H stretch. This is
the same physics that makes the vibrational heat capacity of a stiff mode
approach zero: a mode that cannot be thermally excited neither stores energy nor
moves further.

#### Why the two normalisations must never be crossed

The two physical answers use `eigenvector_canonical`; the exaggerated one uses
`eigenvector_display`. **They are not in the same units**, and the amplitude that
pairs with each differs accordingly:

| | eigenvector | its amplitude is in |
|---|---|---|
| exaggerated | dimensionless (max = 1) | **Å** |
| physical | 1/√mass ($\sum m_i\lvert L_i\rvert^2 = 1$) | **√amu·Å** |

Each pairing multiplies out to ångström of motion — but only within itself.
Feeding a display eigenvector into a physical amplitude, or the reverse, produces
a picture that is wrong **without looking wrong**, which is precisely why the
backend ships two fields, one for each pairing.

For the same reason an **export records which pairing produced it**
([`vibrationview.md`](?doc=web/vibrationview.md) § 12.2): the amplitude alone
does not say what it means, so it travels beside its normalisation and neither is
written without the other.

#### Where each piece is computed

The physics is the **tab's**, not the viewer's. VibrationView holds no frequency,
no temperature and no physical constant — it receives a displacement array and a
number and multiplies them ([`vibrationview.md`](?doc=web/vibrationview.md)
§ 12.2). `lib/spectra/core.js` takes the amplitude the result states for the
mode (`zero_point_amplitude_amu12_ang`, above) and chooses the eigenvector that
pairs with it.

### 4.2 The sentence under the viewer — which atoms the mode belongs to

Under the 3D box is one line describing what you are watching:

```
the motion is 91% C, 9% H · nothing moves further than 0.173 Å from rest,
16% of that atom's bond · drawn exaggerated
   └── whose mode ──┘        └──── how big, against a yardstick ────┘   └ real? ┘
```

Each part answers a question a bare number leaves open.

**"the motion is 91% C, 9% H" — whose mode is it.** Each element's share of the
mode, computed as its part of the mass-weighted motion:

$$
\text{share of atom } i = m_i\lvert L_i\rvert^2 \Big/ \sum_k m_k\lvert L_k\rvert^2
$$

This is the **kinetic-energy distribution**, the standard way a mode is assigned
to the atoms that carry it. For a harmonic mode the ratio is the same at every
phase of the oscillation, so it is a property of the mode and not of the instant
you look at it.

> **Why mass-weight it.** Naming the atom that moves furthest would answer
> *hydrogen* almost regardless of the mode: a light atom travels further for the
> same energy. In the benzene-dithiol result it is a hydrogen in **32 of 36
> modes**, including the 1648 cm⁻¹ ring stretch, where the hydrogens carry
> **9%** of the motion. Weighting by mass agrees with textbook assignments: 92% H
> for the C–H stretches at 3175 cm⁻¹, 91% C for the ring stretch, 49% S for the
> 205 cm⁻¹ mode.

**"nothing moves further than 0.173 Å from rest" — a ceiling, not a subject.**
Every atom in the picture stays inside it. It is measured to *one extreme* of the
swing, so an atom covers twice this between extremes. The atom concerned is
deliberately **not named**, for the reason above.

**"16% of that atom's bond" — the yardstick.** 0.173 Å is a number; "a sixth of a
bond" is a picture. The comparison is against that atom's own nearest-neighbour
distance, since a C–H bond is short and an Au–Au contact is long. Beyond 3.0 Å
the line says *nearest contact* rather than *bond*, because calling it a bond
would be a claim rather than a label.

**This yardstick reads one move; the bonds are another rule, on purpose.**
Which atoms are bonded — the bonds a mode's frames are checked against and
the load door serves per mode (`results.bonds`, `modes[].bond_stretches`) —
is the vibration's bond rule, covalent radii × 1.2 *(the user, 2026-11-28)*,
`chemistry.bonds_of` ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 5.10 ①). The nearest neighbour is right for this sentence — the bond the
moving atom hangs from — and wrong as a list of bonds: methanol's oxygen's
nearest neighbour is its hydrogen and its carbon's a methyl hydrogen, so the
C–O bond would be in no atom's reading, nor any ring C–C of benzene. Each
stays where it is right.

**"drawn exaggerated" — is it real.** § 4.1: exaggerated is a drawing convention;
the two physical settings are measurements. This is the one thing a reader must
not get wrong about a number quoted from this panel.

#### Where the composition is computed, and why there

**Each atom's share in the file, the element sums on the server** — in
`/api/spectra/load`, never in the browser.

The share needs atomic masses, and the browser has none. **The result
states its own** — `equilibrium.masses_amu`, the masses its analysis
weighted by ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.2, I3),
stated by `prep` from `chemistry.atomic_mass`, the name for ASE's IUPAC
standard weights. Typing 118 masses into this program — in Python or, worse,
into JavaScript — would have been a second source of truth that no test
would notice going stale.

**Each free atom's share is the result's own**: `motion_share`, stored
beside the mode it is derived from, checked on read against the one
derivation and worked out again by it
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6, § 6.11 § 3);
the panel's sums are of those shares — so every result shows the line the
moment it is opened, and a person reads each atom's share from the file
without molbuilder. **The element
sums are a view, made at load**: each free atom's share summed by its
element, its species label's name (`SpectraResults.atoms_weighted`,
`Structure.chemical_symbols` — `Au` for `Au1`, a label's name taken as
written). Grouped another way — by species label, by region — they are the
script door's (`engines/vibration.md` § 6.11 § 6), not the panel's.

The sentence is assembled in `lib/spectra/core.js :: _reportSwing`.

### 4.3 A mode's frame set — *Write frame set…*

On the selected mode, **Write frame set…** writes the mode as one
multi-frame structure pair a transport calculation cites, in the state the
person names — the motion toolkit's doors' set
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4, § 6;
the user's decision, [`engines/vibration.md`](?doc=engines/vibration.md)
§ 6.11 § 9 item 2: the doors write a mode's own set, its state asked every
time — the dialog's two, thermal at a temperature or $n$ quanta; the command
line's three; any other chain a script's). The
dialog asks three things and then where to save: **the mode's state**, its
values, and **three, five or seven frames** — three by default; five and
seven the check on three ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.3).
The states are the toolkit's
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2), each
asked every time — a temperature stated nowhere is never assumed:

| the state | its fields | the note under them |
|---|---|---|
| **thermal** (the default) | **the temperature** *(the user, 2026-10-28: the spread, stated as a temperature, replacing the maximum displacement)* — of the motion the frames sample: the junction's, or for a mode pumped at random moments its effective temperature ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2a.1). The box starts at the run's thermochemistry temperature — the result's `thermo.temperature_K` — separate from the animation's (§ 4.1); a result that states none starts it empty, and the dialog does not go on until one is typed | $n$, $\sigma/Q_{\mathrm{zp}}$, the outermost move, the bond line |
| **$n$ quanta** | a whole number of quanta, 0 or more; no temperature | $\sigma/Q_{\mathrm{zp}} = \sqrt{2n+1}$, the outermost move of the $n$-quanta rule, the bond line |

Each state's fields are shown for it alone (the form dialog's `show`,
`lib/dialog.js`). **The note is the load door's**, asked at the state the
fields hold (`frameset_state`, § 6): the toolkit's readout for this mode
(`vibration_frames.readout`) — the state in its chain's words, first (its
`state`, the mode bound to the chain the fields name, the frame set's
`assumptions` row's,
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5.1), its
mean number of quanta (*1 quantum*, *2 quanta*), its spread against the
zero-point one, and how far the outermost frames move the atom that moves
most for the rule chosen (the mode's state's `outermost_move`;
`science/vibrational-averaging.md` § 5), beside this mode's largest zero-point
atom move (the record's `largest_zero_point_move_ang`), and **what the
straight line does to each bond** for that rule — the readout's
`straight_line_stretch` line: the largest straight-line stretch against its bond's own
zero-point width, and where it exceeds the width, that the frames leave the
harmonic picture there
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1) —
said, never asked to confirm, nothing refused. **Many quanta are
said and asked to confirm** *(the user, 2026-11-24)*: where the state's quanta
put more than 1 eV into the mode — $\langle n\rangle h c\tilde\nu$, far up
its ladder, where the harmonic picture the frames are drawn from may no longer
hold (`vibration_frames.HARMONIC_LIMIT_EV`; a torsion can leave it well
below, [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 7 item 1) — the note says so, and
*Next* asks *Write anyway* before the save (the one confirm,
`warningModal.confirm`); a No writes nothing, and nothing is refused. A state changed asks
the door again once the typing pauses — the state in the dialog's own ask
alone, never carried on the tab's later loads (§ 7) — and the note speaks only
of the state the fields hold, never of an answer still on its way; the dialog
is anchored at its top and its note never shrinks while it is open, so
nothing under the pointer moves as an answer arrives
([`ui-contract.md`](?doc=web/ui-contract.md) § 11). Each state's frames
are its own Gauss rule, frame 0 the relaxed geometry
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4).

**Then where in the tree to save the pair**: a folder, then the set's name
alone — `mode6` offered for mode 6 — written as `<name>.xyz` and
`<name>.molstruct.json`, the extension added by the save-where question
(`chooseSavePath`, [`projects.md`](?doc=web/projects.md) § 5). The page writes
nothing itself: it asks the doors' set (`vibration_frames.frameset_from_mode`,
through the toolkit's run door and one writer) through
`POST /api/spectra/frameset` (§ 6), the state's arguments beside the mode, the
frame count and the pair, and shows its answer — each frame, named from 1
as every message names one (*frame 1 of 5*, `model/structure.md` § 2.2e),
its $q/\sigma$, largest atom move and weight, the bond check's line
(`straight_line_stretch`, the words the command line prints), the pair's path, and
what the writer said — the bond check's sentence among it where a straight-line stretch
exceeds its bond's width. Which electrode atoms the
frames move is a transport calculation's to say when it cites the set
([`engines/transport.md`](?doc=engines/transport.md) § 2a.9); the writer
checks only its held atoms. The animation's amplitude (§ 4.1) is a drawing
choice and never this input.

## 5. The standalone tab — from a structure to a description

On `/spectrum-calculation` the page is a short vertical workflow:

1. **Inspect the structure.** The top card is the Structure-optimization tab's
   ([`tabs.md`](?doc=web/tabs.md) § 3, `lib/structure-card.js`): a **read-only
   MolView** ([`molview.md`](?doc=web/molview.md)). Pick a `.xyz`/`.pdb` in the
   Projects sidebar and load it; the card shows the 3D structure plus its atom
   count and formula, read straight off the loaded model. **A reload keeps the
   structure and what the forms hold**, as on the Structure-optimization tab
   *(the user, 2026-11-14)*: the structure as the tab's own draft
   (`spectra:panel`, [`workspace.md`](?doc=web/workspace.md) § 2), every part of
   the form in this browser tab (`formSchema.keepInTab`).
2. **Charge and spin.** The chemistry card holds the three fields — *Net
   charge*, *Spin treatment*, *Unpaired electrons* — one setting for both
   engines, drawn once (`GET /api/build/schema/common?calculation=vibration&surface=state`,
   [`form-schema.md`](?doc=web/form-schema.md) § 1.3), and below them the
   charge and spin each engine form's vibration will carry — the one
   electronic-state class's answer for exactly what the forms say, about the
   structure the viewer holds, each value with its reason
   (`POST /api/structure/analyze`,
   [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
   § 2a). It fills nothing in: leave a field blank and it is worked out; type a
   value to state it, and the answer follows. The fields sit beside the answer
   they are worked into, so the person reads what a blank becomes where they
   leave it blank.
3. **The calculation — what you want from it.** One card for each result,
   in the order a person decides them: **Frequencies and mode shapes**
   (relax first, or the box saying the structure is already relaxed),
   **Infrared** (*Compute IR intensities*), **Raman** (*Compute Raman
   intensities*, and *Raman for*: **All modes**, or **Modes in a frequency
   range** with its *Raman from* and *Raman up to* in cm⁻¹), **Thermochemistry** (the
   temperature); then the output switches. These, with the charge and spin
   of step 2, are the settings every engine of the vibration shares — one
   meaning and one default on both — so they are drawn **once, before the
   engine is chosen** ([`engines/template.md`](?doc=engines/template.md)
   § 6.2a; `GET /api/build/schema/common?calculation=vibration`, the
   charge and spin left to step 2). Infrared is on and
   Raman off unless you say otherwise, and Raman is for all modes unless you
   give a range, on both engines
   ([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1). *Raman for*
   is greyed out until *Compute Raman* is ticked, *Raman from* and *Raman up
   to* until *Modes in a frequency range* is chosen — a greyed-out field keeps what
   was typed, and enters nothing (`active_when`,
   [`form-schema.md`](?doc=web/form-schema.md) § 1.3). A range is chosen
   before any calculation, so it is the one choice that can be made then:
   a chemist knows where the bands are (2800–3200 cm⁻¹ for C–H stretches),
   and above about 300 cm⁻¹ leaves out a gold junction's many slow modes. On
   PySCF the range narrows nothing — its Raman is every mode at once — and
   the settings gate says so.
4. **Pick the engine, set its own parameters.** An engine strip — the same
   widget the Structure-optimization tab mounts, `lib/tab-strip.js` over
   the shared sheet, two buttons over two mounted forms — offers **PySCF**
   and **SIESTA**. Both forms are **built from the
   CATALOGUE**, narrowed to (engine, vibration)
   (`GET /api/build/schema/<engine>?calculation=vibration&surface=own`), through the
   same door and the same renderer as the Structure optimization tab, so a parameter is
   defined once and rendered the same everywhere
   ([`engines/template.md`](?doc=engines/template.md) § 6.3; the items each
   engine shows and why are [`engines/vibration.md`](?doc=engines/vibration.md)
   § 3.1). The strip's choice is the **description's engine** — what the
   live checks validate against and what the hand-over sends — and never a
   parameter of the deck. **The structure decides the default**: a structure that
   repeats or continues along an axis switches the strip to SIESTA and says
   why, because PySCF computes a repeating structure as an isolated cluster
   — a note, not a refusal (`engines/vibration.md` § 3.3); a click on the
   strip beats the default. The chemistry card answers for both forms.
   **Each engine's form holds only that engine's own settings**
   (`&surface=own`), in the same cards, each title naming the engine
   (*SIESTA · Raman*): on SIESTA, under *Raman*, *Light along* and the
   optical calculation's settings, and under *Frequencies and mode shapes*
   its relaxer's settings and the force-constant step; on PySCF, under
   *Frequencies and mode shapes* geomeTRIC's relaxation settings, under
   *Thermochemistry* the pressure, and *Orbital energies along a mode* —
   the probe, with its own *Mode selection*, not tied to Raman; then each
   engine's method, convergence targets, budget and output files.
5. **Send to Task setup.** The line beside the button names the folder a
   Send writes into, the sidebar's, and the live check asks of it, as on the
   Structure optimization tab ([`tabs.md`](?doc=web/tabs.md) § 3). The Send button runs the general hand-over
   ([`handover-procedure.md`](?doc=web/handover-procedure.md), via
   `lib/task-handover.js` — the same door `/structure-optimization` uses):
   the server renders the parameter template, the structure pair and
   `task.1st.json` (carrying `calculation: "vibration"`) and writes them into
   the selected folder, every file or none, and Task setup finishes shape and stages.
   **This tab renders no deck** — the deck is written by `prep`, on the
   machine that runs it
   ([`execution/script-preparation.md`](?doc=execution/script-preparation.md)).

When the job runs it writes a `.spectra.json`; picking that on the Results
tab is what fills the chart, and a run still going is followed there (§ 7). On SIESTA the run's force-constant call leaves
`<label>.FC`, and the run's own Python — `mb_vibration.pyz`, run by each
call's run script — derives the modes from it and writes the same file at
the run's root, so the launch is the last step on both engines
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.11 § 3).

## 6. The API door

Four spectra routes — the ARTIFACT reader, the export, the frame-set door and the
displacement sweep's reader (full shape in [`web-api.md`](?doc=web/web-api.md)); the
compute half goes through the catalogue schema + hand-over doors (§ 5):

| Route | Does | Returns |
|---|---|---|
| `POST /api/spectra/load` | parses an existing `.spectra.json` into display data, with the page's constants beside it — among them `engine_words`, each engine as the engine table names it, which the run summary's *Engine* line says the result's engine by (a file naming an engine the table does not hold, by the file's own word) — and with what the page asks: `temperature_k` (§ 4.1), `frameset_state` (§ 4.3), `infrared` (§ 3.2), `raman` (§ 3.3) and `activity_share` (§ 2.1); each probed mode served its `probe` (§ 3.1), always — what each ask serves is [`web-api.md`](?doc=web/web-api.md)'s row | `{ok, results}` — the result whole, its force constants among it, which the page does not read (`web-api.md`'s row) — `results.infrared` the infrared view where the result has one, `results.raman` the Raman view when asked, `infrared_said` and `raman_said` the door's reason where it could not give one — or a **typed** error carrying a `kind` string (missing → 404, wrong schema version → 422, malformed or bad-field → 400) so the UI can react without reading the message |
| `GET /api/export` | `?path=` the result the viewer shows, `format=` `netcdf` or `csv`, and what the vibration's export asks ([`model/datafiles.md`](?doc=model/datafiles.md) § 5a), the view's (§ 3.3) — the calculation's vibration data files and the Raman view, one zip ([`web-api.md`](?doc=web/web-api.md)'s row) | the zip, its name the server's, a sentence beside it in `X-Molbuilder-Said` — or `{ok: false, error}`, 400 naming what is refused, 404 for nothing there |
| `POST /api/spectra/frameset` | `{path, mode, nodes, out}` and the state's argument — `temperature_k` or `quanta` as the dialog names the state, or `mean_quanta`, which the doors' set takes too — the loaded result, whose folder the server takes as its run's, the frame count one of the load's `constants.frameset_nodes` (`vibration.OFFERED_NODES`; § 4.3), and the pair to write (the tree picker's choice), each fenced inside the tree as `/api/spectra/load`'s path is — through the motion toolkit's doors' set, `vibration_frames.frameset_from_mode` (`engines/vibration-frames.md` § 4, § 5, § 6: a mode's own set, its state asked every time) | `{ok, path, written, frames: [{q_sigma, max_atom_displacement_ang, weight}], lines, holds, said}` — each frame's line and what the state holds in the words the command line prints, the pair's full path the folder announced (§ 4.3) — or the writer's refusal in its words |
| `GET /api/spectra/sweep` | `?path=` a SIESTA vibration's `<label>.fc-sweep.json` — read through its reader, the registry's `fc-sweep-json`, for the Results tab's sweep page (`results.md` § 0.2) | `{ok, record}`; a record of another version, or one that does not read, its reader's refusal, a 400 in its words with its way on |

Each follows the app's `{ok: …}` envelope convention, the export's file
aside. The form schema comes
from the catalogue door — what both engines share, once: the charge and spin
(`GET /api/build/schema/common?calculation=vibration&surface=state`, step 2)
and the other settings (`GET /api/build/schema/common?calculation=vibration`,
step 3) — and each engine's own
(`GET /api/build/schema/<engine>?calculation=vibration&surface=own`).
Frozen atoms travel with the structure, never as a form field (§ 8).

## 7. Live updating, and what a reload does

The file is the one picked in the Results tab's dropdown — the only route; a
second way to name a file would be a second answer to which file is shown
*(user, 2026-09-28: the dropdown is the only route, and a still-running result
is followed until its phases finish)*. If you pick a spectrum whose calculation
is still running, the viewer **follows it by itself — it polls
`/api/spectra/load` every 2 seconds** and redraws as new modes arrive, and the
status line above the phase dots says it is following, the run's own
detail beside it — a run of points' count (`execution/runs-of-points.md`
§ 1.4). (That's a faster
cadence than the trajectory viewer's 15 seconds — a spectrum job produces its
phases in quicker bursts.) The poll stops when the run is no longer live —
finished, failed or never launched, the state the server sends with the file
from the one door ([`results.md`](?doc=web/results.md) § 4.1) — when the file
goes away or keeps failing to load, and with the viewer — another pick, or
leaving the tab. The phase dots say how far each phase got — the infrared
intensities with their own flag, `phase_ir`; a phase it never asked for reads
`not requested` from the first write
([`engines/vibration.md`](?doc=engines/vibration.md) § 4.9) — and a run that
stopped between phases says so on the status line, in the run's own words.
A phase flag never stops the poll: a run killed mid-phase states no
completion, and only the run's state says it has ended.

**Coming back to the tab asks the file on screen once more**, as a poll asks
it, live run or not — so a phase written while you were away is drawn, and the
mode, the animation's camera and the level diagram's zoom you left stay as
they were, and an ask that fails says so on the status line in the door's
words, the drawing kept; coming back is the page turning visible, the one event the viewer listens to, as the Results tab's
picker does ([`results.md`](?doc=web/results.md) § 2.1, *Come back to the
browser tab*).

Like every Results-tab viewer, the spectra viewer is a small **state machine**
(idle → loading → loaded / watching → error), and **Reload opens the same file
afresh** — the same reset a file-switch does. The full "which state
resets what" rules live in [`results.md § 4`](?doc=web/results.md). One thing
specific here: your view **preferences** (the broadening width, the animation
amplitude and speed and its pairing, the thermal temperature, the table's sort
and filter, and the choices the bar applied (§ 2.1) — the infrared's
direction and partition of § 3.2, the Raman's laser and width of § 3.3, the
share the verdicts are taken at) **survive a page reload**, not just a file-switch, and are applied as they
land as the person's own change would be: each control's readout, and what it
drives — the chart's width, the table's filter and order, the animation's
size and speed. **Read back, they are the file's ask**: the
read is async, so once it lands the file on screen is loaded again with them
where they ask something other than the load did — its thermal spreads, its
references and its infrared at the remembered choices. **An answer to an
older ask** — a load or a poll that left before *Update* applied a change,
or before the temperature changed — is drawn, then the file is asked again
with the choices as they now are, so a laser applied while a poll is out is
never undone by its answer. A stored value is
restored only where its control holds it — a choice among its select's
options, a temperature of 0 K or more, a share its rule takes (§ 2.1) — so a value the door would refuse
never turns every load into a refusal, nor a pairing the page has no name
for into a blank one.

**They are kept where everything else is kept** — the workspace
([`workspace.md`](?doc=web/workspace.md)), as the draft of the tag
`results:spectra:ui`. That is the same lane MolView uses
for a viewer's camera, frame and switches
([`molview.md`](?doc=web/molview.md) § 11.2b, "looking is not changing"), and
it matters that it is not a second store of its own: `workspace.md` § 4
promises *one way to save and one way to load*, and a private one here would
be a second home for Results-tab state — which is what the tag exists to
prevent. So these knobs follow the project, not the browser tab.

Two properties, because both are visible when they fail. **A stored value is
not trusted**: a slot outlives a rename and the file is editable, so a knob is
restored only when its key is one the bucket declares *and* its type matches
the default's — a `broadeningFWHM` of `"abc"` is dropped rather than handed to
the broadening maths, and a payload whose version is not the current one is
ignored whole. And **writes are disarmed until the restore has finished**,
because the defaults are announced while the tab initialises and a write fired
then would overwrite the very value being read back. If the workspace is
unreachable the knobs stay at their defaults and the viewer works; a
preference is a convenience, not the result.

## 8. Frozen atoms travel with the structure

Frozen atoms are **structure-side facts**: they live in the model as a region
and ride the structure's own files — the `.molstruct.json` half of the codec
pair the hand-over writes — never a form field
([`archive/2026-08-20-spectra-migration-plan.md`](?doc=archive/2026-08-20-spectra-migration-plan.md)
§ 2). They are the atoms labelled `frozen_atoms` on the **Molbuilder** tab
and saved with the structure there — this tab's inspect card is read-only and
changes no label ([`molview.md`](?doc=web/molview.md) § 9.4) — so a structure
loaded here brings its frozen set with it; the Send button exports the model
**in one read** (`exportFile()`), so what you see frozen is what the
calculation holds fixed.

**Frozen means frozen through every phase** (user ruling 2026-08-21). When
the deck relaxes, the relaxation holds the same set fixed — it writes
geomeTRIC's `$freeze` constraints file, the same mechanism the optimization
deck uses; under `already_relaxed` there is no relaxation and no constraints
file — and the Hessian is built over the free atoms only either way. Which atoms to freeze is
the user's own call: the tab never second-guesses the set, and nothing warns
you off a choice you made on purpose. What the calculation DOES say, out
loud, is what the freeze means for the numbers: the deck states the regime
(the free atoms' block of the true Hessian, *vibrational-only*
thermochemistry), the preflight names the frozen count **and how many
whole-body motions survive it**, the artifact records what was removed
(`removed_motions`, § 9b), and the Methods paragraph spells out that the
reported frequencies are those of the free atoms moving in the field of the
fixed ones.

**How many vibrations that leaves is not $3N-6$, and it is not free either.**
Freezing removes the whole-body motions that would move a frozen atom — and
leaves the ones that would not. Two frozen atoms still let the rest of the
molecule turn about the line through them — unless the surviving turn moves no
free atom, as with both oxygens of CO₂ held; one frozen atom leaves all three
rotations about it; three non-collinear frozen atoms leave nothing. Those
leftovers are not vibrations and must not reach a spectrum or a thermochemistry
sum. **[`science/normal-modes.md`](?doc=science/normal-modes.md) owns that
rule** — the count, why the leftovers are projected out before diagonalisation
rather than spotted afterwards, and the acceptance test. Nothing here or in the
emitters re-derives it.

An anchored molecule does not **translate**; whether it rotates depends on
where its anchors are: with both sulfurs of BDT held, the ring still turns
about the S···S line (a measured 36th mode at −0.93 cm⁻¹, 100 % that motion).

**And the two lists must PARTITION the atoms — checked, not assumed.**
`SpectraResults` refuses at construction unless `free_atom_idxs` and
`frozen_atom_idxs` are disjoint *and* their union is exactly
`range(n_atoms_total)`, and unless every mode's eigenvector carries one row
per free atom. A result that fails either is a parser or programmer error,
and catching it where the object is built beats meeting it when the viewer
tries to draw a displacement.

> A count is not a partition: `free=[0,1,5]`, `frozen=[]`, `n=3` has three
> indices for three atoms, one of them not an atom, and that displacement would
> be silently dropped from the scatter. Counting says *how many*; a partition
> says *which*.

Frozen atoms are never a form field: a form default would be a **second
copy** of a structure fact, editable into disagreement with the structure it
describes.

**The relaxation record travels the same way**. A pair exported
from the Results tab of a finished relaxation carries `info.relaxation` beside
`info.calculation` ([`model/parse.md` § 5b.1](?doc=model/parse.md)); the tab
reads nothing of it itself — the gate does, and its findings land on the
`already_relaxed` card like every other finding about that field, so the
record is displayed where the choice is made
([`engines/vibration.md` § 2.2](?doc=engines/vibration.md), the record table).
The Metadata pane of the viewer shows the raw store.

## 9. Where the module stands — ESM status

The design goal for every front-end module is a **concealed, independently
reusable ES module**. Spectra is **partway there**:

| File | Role | ESM today |
|---|---|---|
| `static/spectra/viewer.js` | the standalone-tab controller | **yes** — a real ES module (it imports the structure card, `lib/structure-card.js`, which mounts MolView) |
| `lib/spectra/core.js` | the shared engine (chart, table, animation, API) | **no** — still a classic global-registered script (`window.molbuilder.spectraInspector`) |
| `lib/inspectors/spectra.js` | the Results-tab presenter | **yes** — a native ES module (it imports VibrationView's `mount`) that registers through the global `molbuilder.inspectors.register` |

So the engine still loads as a plain script and the presenter registers
through `window.molbuilder`, relying on the runtime registry to sequence
them. Converting both to ES modules is still to do, and no item in
`plans/plan.md` holds it: they convert together with the **`inspectors` →
`presenters` rename** — one pass that does the file-viewer registry *and* the
heavy engine cores it mounts (this `lib/spectra/core.js` among them), since
converting them rewrites those files anyway. See
[`presenters.md`](?doc=web/presenters.md) and
[`overview.md`](?doc=web/overview.md) § 6, which lists what remains.

## 9a. Which modes get the expensive treatment, and what the paper says

**Two things the deck decides that nothing else can, and both end up in what
you publish.**

### 9a.1 Which modes get the extra calculations

Two results are computed mode by mode, and each has its own choice of modes
— one meaning per setting ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 3.1):

**Raman, on SIESTA: *Raman for*** — shared by both engines, under *Raman*,
live while *Compute Raman* is on. Each picked mode costs SIESTA two optical
calculations, at $\pm\delta Q$ along it ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.11 § 9):

| | picks |
|---|---|
| `all` *(the default)* | every mode |
| `range` | the modes whose frequency lies between *Raman from* and *Raman up to* (cm⁻¹, either may be blank) |

PySCF's Raman is every mode at once, from its polarizability sweep, so on
PySCF the choice narrows nothing and the settings gate says so in one line.
No list of mode numbers is offered: before the run there are no modes to
number. *(Picking modes from a finished spectrum, and leaving out the modes
symmetry forbids, are planned — plan § 1ah.)*

**The orbital probe, on PySCF: *Mode selection*** — on PySCF's own form,
under *Orbital energies along a mode*. Electronic structure at the nodes of a
mode's state is an SCF at every node but the middle one, per mode, so which
modes get one is a real cost decision:

| | picks |
|---|---|
| `skip` *(the default)* | none |
| `all` | every mode, within the frequency window when one is given |
| `explicit` | exactly the indices you list — numbers from an earlier run of the same structure |

Modes are never chosen by **Raman activity**: the probe measures how the gap
moves along a mode — $\partial\varepsilon/\partial Q$, which follows its own
selection rule — and in a centrosymmetric molecule the Raman-bright modes are
exactly the infrared-dark ones. The frequency window is the cost control, and
`all` is cheap where it matters — 8 SCFs for CO₂.

**The frequency window filters `all` (`skip` selects nothing) and is IGNORED by `explicit`** —
naming a mode by index is saying *that one*, and a window that silently
dropped it would answer a question you did not ask. So the form greys out
the window outside `all`, as it greys out the explicit list outside
`explicit` — each field's `active_when` *(user, 2026-09-28)*.

**A run probes every mode its selection names** and takes nothing from an
earlier run's file (`engines/vibration.md` § 4.8).

### 9a.2 The Methods paragraph is composed, not written

`render_methods_md` builds the Markdown that ships **in the emitted script's
header and beside the finished result** — one composer, so the two cannot
describe different calculations. Every prose decision comes off the config:
the level of theory (`PySCFConfig.is_dft` — under Hartree–Fock no functional),
basis, the dispersion correction on either method with its own papers, the
selector above, the probe's nodes and their temperature
([`engines/vibration.md`](?doc=engines/vibration.md) § 4.10) and the frequency window.

It is composed **once, before the run**, and says *what will be done*; the
mode count it states is the run's by construction, and the load path adds the
one sentence only the run can settle — which infrared route ran
(`with_ir_route`, [`engines/vibration.md`](?doc=engines/vibration.md) § 4.10).
**The engine fragment** is passed IN by the caller, because this composer is
engine-ignorant on purpose; the one producer that has an engine knows which
it is.

`extract_citation_keys` reads the bibliography keys back out of the rendered
prose, so what is cited is what was actually said rather than a second list
kept beside it.

## 9b. Where every number comes from — the file's contract

**This is a quantitative result, so the chain from the engine's output to the
number on screen is written down** — and it is written with the calculation,
not with the tab: [`engines/vibration.md`](?doc=engines/vibration.md) § 6
holds the result file's contract — every key and who writes it (§ 6.2), a
mode (§ 6.3), the provenance table saying what molbuilder only passes through
and what it **derives** (§ 6.4, with the two rules that table enforces: a
passed-through number is not ours to test, a derived number's rule is
callable and never only script text), what a SIESTA file looks like beside a
PySCF file (§ 6.5), the activity classes and the element shares derived at
serialisation and at load (§ 6.6), and what the reader refuses (§ 6.7). This
tab reads that file and draws it; what is derived at load is computed on
the server and served beside the file's own fields — the element-share
sentence of § 4.2, for the reason given there, and each probed mode's probe,
`modes[].probe`: the record's values and its views (§ 3.1;
[`engines/vibration.md`](?doc=engines/vibration.md) § 6.11 § 4).

### 9b.3 A second engine, and what the file says when a number is missing *(user, 2026-09-23)*

The calculation has **two engines** (chosen 2026-09-21;
[`engines/vibration.md`](?doc=engines/vibration.md) § 1.3): PySCF for isolated
molecules, SIESTA for slabs and junctions — where the point is consistency,
the same pseudopotentials, orbitals and functional as the transport the modes
will be displaced for. SIESTA yields **frequencies, mode shapes and, with *Compute IR* on, every
atom's charge at every force-constant step** — the free atoms' infrared derived from
them (§ 3.2) — and, where its optical calls ran, the Raman at a laser the
person names (§ 3.3; [`engines/vibration.md`](?doc=engines/vibration.md)
§ 5.11 § 10). So the file has to carry a result with pieces missing, and say so.

**One file, every engine; a missing number is ABSENT, never zero.** `engine`
names who produced the file. A key an engine cannot produce is absent or
`null`, and a reader treats that as *not computed* — a different statement
from `0.0`, which is a measured absence (`ModeData`'s own rule, and the
`partial` activity class). The consequences, for an engine that cannot
compute a channel and for a run that did not ask for one:

| where | what a reader sees |
|---|---|
| the chart | **mode positions, not a spectrum**, when no mode carries a strength — a SIESTA result with neither an infrared nor a Raman view (§ 3.2, § 3.3): one line of one height at each mode, no curve, no height scale, no width or display-floor control, and one sentence above them saying which case it is (§ 2) *(user, 2026-09-28)*. With some strengths computed — a SIESTA result's infrared of the free atoms among them — a lane whose channel is missing says *not computed* across its panel, its axis naming the quantity alone — SIESTA's Raman, before a laser is applied, the words of § 3.3 (`spectrumchart.md` § 6.2) |
| the rug | part of the chart: every mode, in the `partial` colour where nothing was computed for it — never `silent`, because nobody looked |
| the modes table | **a column the file's route cannot compute is not shown** — the per-mode orbital columns on SIESTA, read BY ROLE: the file's own config carries no switch for them; the IR column and the charge-moved column on SIESTA only where the result states its charges (§ 3.2); the Raman column where the run asked for Raman — not where it was asked and none computed, a SIESTA range that kept no mode (§ 3.3). Within a route, a `—` in a cell, not a `0.00`; the CSV export follows the table |
| the electronic-structure tab | on SIESTA: the electrons' response along a mode is the projected density of states at structures displaced along it — **planned** ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10, its decisions D1–D8), not built — and the tab says so; it never names the probe's *Mode selection*, which a SIESTA vibration does not have. On PySCF: *not requested* under `skip`, *not in the selection* for a mode the selector left out |
| the run summary | *not computed on this route* for every channel the route lacks — the per-mode orbital energies on SIESTA — by the same rule; *not requested* where the run did not ask — the load door's one reading for the infrared (`infrared_asked`), its phase for the rest, on either engine, a run with *Compute IR* or *Compute Raman* off among them; a SIESTA result's Raman, where its optical calls ran, the route and the step its calls were pushed by (`raman_step_words`), with the view at the laser and its cut, *not given:* and the door's reason, or the laser asked for (§ 3.3), and where Raman was asked over a range that kept no mode, *none computed — the Methods paragraph says why*; a SIESTA result's infrared, where it states its charges, *from the run's charges* — the view (*the free atoms (20), along z, Hirshfeld*), or *not given:* and the door's reason — and where a result asked for one carries none, *none in this result*, the reason itself said once, in the bar's place (§ 3.2) |
| the thermochemistry tab | labelled by its regime (§ 3): on SIESTA the vibrational contributions alone, with what they are good for and where they stop ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.7) |
| the write-up | names what was computed — on SIESTA the charges recorded and the Raman route, its optical calls or none requested; at load the infrared and Raman views shown, their citations among the result's keys (§ 3.2, § 3.3); the file and the viewer name what was not, so an absence cannot be read as a zero |

**What the file carries for each engine** — the molecular-orbital block
optional as a whole, the intensities `null` on every SIESTA mode, the routes
recorded per run, the SIESTA metadata naming the `.FC` file and its range —
is [`engines/vibration.md`](?doc=engines/vibration.md) § 6.5. The tab draws a
`null` equilibrium energy as a dash, never `0.00000000`, says the Raman line by
route rather than by a phase flag, and reads `phase_ir` in the change
fingerprint.

## 10. Test map

The calculation's own tests — the rank rule, the decks, the artifact's gates,
the end-to-end runs on both engines — are mapped in
[`engines/vibration.md`](?doc=engines/vibration.md) § 9. This tab's:
`test_spectrum_results_e2e.py::test_the_animation_stays_in_view_beside_the_views`
(§ 3: the animation beside the table and in view while the page scrolls, and
between the chart and the tabs on a narrow card);
`test_spectrum_results_e2e.py::test_each_vibration_chart_exports_what_it_draws`
(§ 3.1: the levels at the probe's nodes along $Q$, the panel's numbers and the
table's gap shift the load door's, a marked level named so) and
`::test_the_load_door_serves_each_probed_modes_view`; `test_spectra_transition_js.py` (the viewer's
state on each transition, and the older names), `test_the_viewers_follow_a_real_run_e2e.py` (the follow, a poll,
an answer under its own file's name, and the phase indicator, the
relaxation dot included, on every phase record real runs wrote),
`test_inspector_registry_e2e.py::test_a_spectrum_put_away_while_its_mode_box_is_built_leaves_nothing`
(§ 4's mode box still being built when the panel goes, released as it arrives:
the box's stylesheet request held at the browser while another file is picked
from the Results menu, then let go, so the box arrives after its panel has
gone), `test_task_setup_tab.py` (the send flow: the shared
door, the kind, and the browser-vs-CLI byte-compat pin),
`tests/data/the_deck.toml` (the deck runs the science gate),
`tests/test_vibration_e2e.py` (the live water runs),
`tests/test_siesta_vibration_e2e.py::test_the_results_tab_shows_a_siesta_vibrations_free_atoms_infrared` (a SIESTA result on the Results
tab: the modes without a spectrum, the columns and dots by route, the
bar's infrared choices, columns, notes and summary of a result stating its
charges — the free atoms' infrared shown on open, a change applied by
*Update* under the fence (§ 2.1, § 3.2), the vibrational-only
thermochemistry and its bars),
`tests/test_siesta_vibration_e2e.py::test_the_page_asks_the_raman_at_a_laser_and_exports_it`
(a SIESTA result with optical calls: no number before a laser, the laser
applied, the columns, each number in the words the door serves, the verdict
cells, the note's step and cut, the summary and the Export, § 3.3; the
IR cells in the door's words with their marks, the share's box greyed at
the door's default, then at 0.01 and *Update*, the together stretch's Raman
cell and the apart one's IR cell *inactive*, the CSV's mark columns naming
the share and the Export carrying it, § 2.1, § 3),
`::test_the_zero_point_runs_page_names_its_step_in_one_wording` (§ 3.3: the
summary's step before a laser and after, and the ‡ note's, on a run under
the zero-point step),
`tests/test_siesta_raman_step_e2e.py::test_the_page_shows_each_inactive_modes_number_and_its_verdict`
(§ 3.3: the 500 Ry CO₂'s three inactive modes, each cell its served number
and *inactive*, the band its number alone, and the table's CSV each number
unrounded, the verdict and the push as served),
`test_spectra_no_spectrum_sentence_e2e.py` (§ 2's sentence on real results:
a SIESTA result that asked for no infrared and one whose range kept no mode, a
PySCF result with infrared off and one before and during its dipole sweep; and
when the viewer stops waiting, infrared's own flag included, § 7 — the
sentence for an infrared asked of charges that could not be given goes
unseen, no run writing it),
`test_vibrationview_maths_js.py` (the animation's eigenvector math);
`tests/spectra/test_blueprint.py::test_a_channel_no_mode_states_has_no_band_answer`
(§ 3.3: the load door's band answers on the carried methanol — a channel no
mode states answers none, so its lane says *not computed*),
`::test_the_load_door_serves_the_classes_at_the_share_asked` (§ 2.1: the
carried methanol's classes at a hundredth, the share said back, the file
untouched, a share not between 0 and 1 a 400) and
`tests/spectra/test_spectrumchart_handle.py::test_a_lane_whose_values_hold_no_band_draws_none_and_says_why`
(the lane's words where the door's rule finds no band);
`test_the_viewers_follow_a_real_run_e2e.py::test_a_followed_runs_news_keeps_the_box_and_the_zoom`
(§ 3.1, § 4: the probed water's run followed as it goes, the turned molecule
and the level diagram's zoom kept through its news);
`test_coming_back_to_the_tab_e2e.py::test_coming_back_keeps_the_spectrums_view`
(§ 7: the mode and the turned molecule kept);
`test_spectrum_results_e2e.py::test_remembered_settings_show_in_their_controls`
(§ 7: the speed and size moved, the page reloaded, their readouts; § 2.1,
§ 3: the share's box greyed at the door's default, a share typed and the
water's Raman cells each its number in the door's words and its mark, the
CSV's mark column, the box and the marks kept through the reload, the box
cleared greyed at the default again),
`::test_each_infrared_cell_carries_its_mark_at_the_share` (§ 3: the PySCF
probed water's IR cells in the door's words with their marks at a tenth, the
CSV's numbers as served and its `ir_active_share_0.1`) and
`::test_the_line_under_the_box_follows_the_size` (§ 4.2);
`::test_what_a_frame_sets_state_means_is_served_as_the_script_says_it` (§ 4.3:
the load door's readout at each state, the script's own numbers) and
`::test_write_frame_set_asks_the_state_and_writes_it` (§ 4.3: each state's
fields, the note in its words, the dialog's top and *Next* still as the note
changes, many quanta asked to confirm, the set written that state's) — the
readout's and the doors' rules are the toolkit's rows,
`tests/test_vibration_frames.py`
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6). Unseen: a mode the
animation refuses (§ 4) — no run writes one, the result's reader refusing a
file whose rows do not fit its atoms (§ 8). Not pinned: what a restored value
drives besides its readout (the chart's width, the table's filter and order),
and a load's refit and its level diagram opened whole.
