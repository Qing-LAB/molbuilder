# Spectra — computing and reading a vibrational spectrum

**Role:** contract
**Domain:** web
**Companions:** [`engines/vibration.md`](?doc=engines/vibration.md) — **the
calculation this tab describes and displays**: the road, the parameters, the
two engines' routes, and the result file's contract (what every key is and
where it comes from); [`web/results.md`](?doc=web/results.md) — the Results-tab shell that
hosts the spectra *presenter*; [`web/presenters.md`](?doc=web/presenters.md) — the
registry that picks it for a `.spectra.json`; [`web/molview.md`](?doc=web/molview.md)
— the read-only 3D viewer the standalone tab uses to inspect the input structure;
[`web/web-api.md`](?doc=web/web-api.md) — every route's full request and reply;
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
— the same numbers asked from a script;
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) — the run that
produces the `.spectra.json`.

> **In short.**
> - The **Spectrum tab** describes a vibration — the structure, the charge
>   and spin, what to compute, the engine — and sends the description to Task
>   setup. It shows no result.
> - The **Results tab** shows a finished (or running) vibration: a chart of
>   the modes' strengths over the wavenumber, a table of the modes, the
>   orbital levels along a mode, the thermochemistry, and the picked mode
>   animated in 3D.
> - **The page computes nothing.** Every number on it is served by the server
>   with the result: the numbers the result file stores, and the **views** —
>   numbers worked out from the result when the page asks, never stored in it
>   ([`engines/vibration.md`](?doc=engines/vibration.md) § 12 defines the
>   word). SIESTA's infrared (from the free atoms' charges, along a direction
>   you pick) and its Raman (at a laser you type) are views; PySCF's
>   infrared and Raman are stored in its result (with atoms held, its
>   infrared along the direction you pick is a view of the stored dipole
>   change). Why SIESTA's Raman needs a laser and PySCF's does not, in plain
>   words: [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
>   § 3, *Static, or at the laser*.
> - **Each strength carries its own mark**: a number below a share of the
>   strongest mode's — a ten-thousandth unless you type another — reads
>   *inactive* beside it, never hidden.
> - A mode can be **written as a frame set** for a transport calculation
>   (*Write frame set…*), and the result **exported** as data files.

A vibration is a calculation of either engine
([`engines/vibration.md`](?doc=engines/vibration.md)): its deck is written by
`prep` through the same checks as an optimization deck, and run by
`launch`. The finished result is a `<label>.spectra.json` with its data file
`<label>.spectra.nc` beside it — frequencies and mode shapes on both
engines; PySCF's infrared and Raman strengths stored in it; SIESTA's charges
at every force-constant step and, where its optical calls ran, their file
`<label>.optical.nc`, from which the page's infrared and Raman views are
worked out ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.5).

The Results tab draws it as an interactive chart — one stacked panel per
channel, sticks over one wavenumber axis — a sortable table of the modes,
and, when you click a stick or a row, a **3D animation of that normal mode**.
**A result with no strength draws its mode positions, not a spectrum**: one
line at each mode's wavenumber, no heights and no broadening — still the
place a mode is picked — and one sentence saying why there are no heights
(§ 2). That happens on a SIESTA result with no infrared view and no laser
applied for its Raman, and on either engine with *Compute IR* and *Compute
Raman* both off.

## 1. Two surfaces, one module

Both surfaces are drawn by one module, `lib/spectra/core.js`, mounted by two
thin page scripts:

- **The Spectrum tab** (`/spectrum-calculation`) — the *describe* half:
  inspect a structure, set what to compute, and Send the description to Task
  setup (this tab writes no deck — § 5). It shows no result; the finished
  spectrum, or one still being computed, is read on the Results tab (§ 7).
  Its page script is `spectra/viewer.js`.
- **The Results tab's spectra viewer** — the *viewing* half. When you open a
  `*.spectra.json` on the Results tab, the viewer
  (`lib/inspectors/spectra.js`, registered as **"Spectra results"**) mounts the
  same module to show it. It never shows the describe form.

The two halves share the module's code and nothing at run time. Which script
asks which route:

```mermaid
flowchart LR
  subgraph TAB["Spectrum tab, /spectrum-calculation"]
    V["spectra/viewer.js: the describe half of lib/spectra/core.js, the chemistry card"]
  end
  subgraph RES["Results tab"]
    P["inspectors/spectra.js: the viewing half of lib/spectra/core.js"]
    X["the calculation's Export bar, lib/projects/downloads.js"]
    C["each chart's Export button, lib/chart-export.js"]
  end
  V -->|"the form's parts"| S1["GET /api/build/schema/common and /api/build/schema/engine"]
  V -->|"checks as you edit"| S2["POST /api/build/preflight"]
  V -->|"the charge and spin worked out"| S3["POST /api/structure/analyze"]
  V -->|"Send"| S4["POST /api/task-setup/handover"]
  P -->|"open, follow, Update"| L["POST /api/spectra/load"]
  P -->|"Write frame set..."| F["POST /api/spectra/frameset"]
  P -->|"Write weights"| WW["POST /api/spectra/weights"]
  P -->|"Write the table"| WT["POST /api/spectra/raman-stages"]
  P -.->|"the laser, width and share applied"| X
  X -->|"what the export takes"| O["GET /api/export/offer"]
  X -->|"NetCDF or CSV"| E["GET /api/export"]
  C -->|"what one chart draws"| CH["POST /api/export/chart"]
```

The form is the kind's three parts — the charge and spin, the other settings
both engines share, each engine's own (§ 5) — each a schema ask
([`web/form-schema.md`](?doc=web/form-schema.md) § 1.3). What each route
takes and answers is § 6.

**What each surface asks of the person** — before the run on the Spectrum
tab, while reading the result on the Results tab:

```mermaid
flowchart TD
  subgraph DESCRIBE["Spectrum tab: before the run, section 5"]
    D1["Charge and spin"]
    D2["Frequencies and mode shapes: relax first, or already relaxed"]
    D3["Infrared: Compute IR intensities"]
    D4["Raman: Compute Raman intensities, Raman for. SIESTA: Light along, the optical settings, Raman step"]
    D5["Thermochemistry: the temperature. PySCF: the pressure"]
    D6["PySCF: Orbital energies along a mode, the probe"]
  end
  RUN["prep and launch: the run writes label.spectra.json"]
  subgraph READ["Results tab: reading the result"]
    B["The bar, section 2.1: Light along, Charges, Laser wavelength, Electronic broadening, Active above"]
    W["The chart, section 2: Lorentzian FWHM, Hide bands below"]
    A["The animation, section 4.1: Amplitude, Temperature, Size, Speed"]
    FS["Write frame set..., section 4.3: the state, its value, 3, 5 or 7 frames, where to save"]
    WT["Each stage's weights, section 3.4: a weight per mode, Write weights, Discard"]
    EX["Export, section 3.3: NetCDF or CSV"]
  end
  DESCRIBE -->|"Send to Task setup"| RUN
  RUN --> READ
  B -.->|"the laser, width and share applied"| EX
```

### 1.1 The examples on this page

Every route this page asks is answered here on the two vibrations molbuilder
carries in its package — **the carried methanol** (PySCF, nothing held) and
**the carried CO₂** (SIESTA, its carbon held), each described in
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1 —
through the app's own test client, in the molbuilder
environment, no server started. The first lines point molbuilder's
projects tree at a scratch folder and copy the two runs into it as project
`P`, never into yours:

```python
>>> import io, json, os, shutil, tempfile, zipfile
>>> from pathlib import Path
>>> import molbuilder
>>> from molbuilder.postprocess import structure_dir, topic_dir
>>> from molbuilder.web.app import create_app
>>> os.environ["MOLBUILDER_PROJECTS"] = str(Path(tempfile.mkdtemp()) / "projects")   # a scratch projects tree
>>> carried = molbuilder.data_dir() / "examples" / "vibration-frames-run"
>>> for name in ("methanol", "CO2"):
...     _ = shutil.copytree(carried / name, structure_dir("P", "spectrum", name))
>>> client = create_app(config={}).test_client()
>>> def result(name):
...     return structure_dir("P", "spectrum", name) / "01_freq" / "run-0" / f"{name}.spectra.json"
>>> def load(name, **ask):
...     return client.post("/api/spectra/load", json={"path": str(result(name)), **ask}).get_json()
```

`load` asks the load route as the page does (§ 6), with only the asks each
section names; an ask left out takes the server's default — light along z,
Hirshfeld charges, a ten-thousandth of the strongest. Run the sections'
blocks in page order in one session: a later block reads `r`, `h` or `ev` an
earlier one set.

## 2. The spectrum chart

The chart is a module of its own, `lib/spectrumchart/`, with its own
contract, [`web/spectrumchart.md`](?doc=web/spectrumchart.md): the spectra
viewer hands it the modes and their strengths; when you click, the chart
tells the viewer which mode was clicked, and the viewer tells the chart which
mode to highlight. What this section describes is what the viewer asks of it.

The chart plots **the wavenumber (cm⁻¹) on one shared x-axis against every
channel the run computed** — one stacked panel each, its own y-axis on the
left, one vertical stick per vibrational mode. A number box, *Lorentzian
FWHM* (cm⁻¹, 20 by default), broadens each stick into a smooth
**Lorentzian** peak so overlapping modes read as one band — the broadened
curve drawn over the sticks; 0 draws the sticks alone.

Below the sticks, **a rug of ticks carries every mode**, coloured by whether it
is active in one channel, both, or neither; a mode dark to **both** techniques
also gets a dotted line across the full height of every panel, because being
invisible to spectroscopy is not the same as not vibrating. The rug's colour
is each mode's class from **the marks the page shows** *(the user,
2026-12-02: "Server decides")* — a view's mark where one is shown (the
infrared view's, § 3.2; the Raman view's at a laser, § 3.3), else the
mode's own at the share the bar applied (§ 2.1) — the class the two make by
the one rule ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6:
`partial` where a mark is none), served with each mode
(`activity_class`), so the tick and the cells beside it never disagree. A slider, *Hide
bands below*, hides bands under a percentage of the strongest peak *in each
channel* (0–25 %) — the rug is never filtered.

**Picking a mode does not mean hitting the line.** Each mode carries an invisible
band reaching the broadening you set on either side of its stick (at least
8 cm⁻¹, so bare sticks stay reachable), and a click anywhere inside it selects
that mode. Bands
overlap where modes crowd, and a click takes the nearest mode; no band is
narrower than 8 pixels on screen ([`web/spectrumchart.md`](?doc=web/spectrumchart.md) § 6.3). Two modes at the
same wavenumber — the carried CO₂'s two bends, modes 1 and 2, both at
324.70 cm⁻¹ — cannot be separated this way; that is what the table is for.

Two special cases are worth knowing:

- **Imaginary modes** (a negative frequency — a sign the geometry is a saddle
  point, not a true minimum) are drawn in **red at their negative frequency**, so
  a bad optimization is visible at a glance.
- **No strengths, mode positions** *(the user, 2026-09-28)*. A result in
  which no mode carries a strength draws
  **one line of one height at each mode's wavenumber** under the heading
  *Mode positions* — no broadened curve, no height scale, and **no width or
  display-floor control**, since there is no height for either to act on
  ([`web/spectrumchart.md`](?doc=web/spectrumchart.md) § 6.2). A click on a line
  picks the mode exactly as on a spectrum. No curve is drawn over mode
  positions: lines of one height under a broadened curve would read as a
  spectrum of strengths wherever modes crowd.

**Why there are no heights — four cases, one sentence.** One sentence above
the lines says which case it is, read from the result's own record on both
engines. Whether the run asked for its infrared is one reading of the
result's own facts, served as `infrared_asked`
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8); whether it
asked for Raman is its `phase_raman`.

1. **The run asked for neither** — *Compute IR* and *Compute Raman* off:
   *infrared and Raman intensities were not requested in this run*.
2. **A strength waits for you, or the server can say why it is missing** —
   a SIESTA result's infrared from its charges or its Raman from its
   optical calls, views worked out when the page asks; a Raman asked with no
   mode on, every call left out; or an infrared asked whose phase has ended with
   none, the result's own facts saying why (`infrared_absent`). The
   sentence then names each channel:
   - the infrared: *no infrared was requested in this run*; *the infrared
     asked of the run's charges could not be given (why: in the bar above
     the chart)*; *the result carries no infrared (why: above the chart)*;
     or *no real mode has an infrared strength*;
   - the Raman: *no Raman was requested in this run*; *no mode was on, so
     no optical calculation ran (the Methods paragraph says why)* — every
     call left out ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md)
     § 3); the bar's words — *type the laser's wavelength — the
     strength depends on it*, or *not given:* and the server's reason — with
     *(in the bar above the chart)*; or, a laser applied, *no mode on has
     both of its sides done* — *yet* added only while the Raman is underway
     or still to come (`phases`, § 3.1); or, a Raman the run computes itself
     (PySCF's) that it does not hold, case 4's words: *the run recorded no
     Raman (its log says why)*.
3. **They are still being computed** — the frequencies, the Raman or the
   infrared underway or still to come, as the load serves it (`phases`,
   § 3.1, *The phase indicator*); the spectrum is drawn the moment a
   strength lands.
4. **The run asked and recorded none, and no reason is stated** — none of
   case 2's, and its run not going: its log says why.

```mermaid
flowchart TD
  Q0{"Does any mode carry a strength?"}
  Q0 -->|"yes"| SP["Spectrum: sticks and the broadened curve"]
  Q0 -->|"no"| MP["Mode positions: one line per mode, no heights"]
  MP --> Q1{"Did the run ask for infrared or Raman?"}
  Q1 -->|"neither"| C1["1. not requested in this run"]
  Q1 -->|"one or both"| Q2{"A SIESTA view, no mode on, or an infrared ended with its reason?"}
  Q2 -->|"yes"| C2["2. each channel: what to do, or why not, in the bar's words"]
  Q2 -->|"no"| Q3{"A phase underway or still to come, as the load serves it?"}
  Q3 -->|"yes"| C3["3. still being computed"]
  Q3 -->|"no"| C4["4. asked, recorded none, no reason stated: its log says why"]
```

### 2.1 The bar above the chart — what the strengths are computed and judged with *(the user, 2026-10-28)*

Some strengths are views the server works out when the page asks — a SIESTA
result's infrared from its charges (§ 3.2), its Raman at a laser (§ 3.3), a
held PySCF result's infrared along a direction (§ 3.2) — and each takes
choices the person makes. Each channel's mark (§ 3) is taken at a share the
person sets. Those choices sit in **one bar at the top of the spectrum
section**, above the chart's width and floor controls:

- **Light along** — x, y, z or a vector (§ 3.2), where the infrared has a
  direction to ask: a held result whose infrared is its charges' or its
  stored dipole change. It is the infrared's alone: a SIESTA Raman's light
  is the run's own (§ 3.3);
- **Charges** — Hirshfeld or Voronoi (§ 3.2), where the infrared is the
  charges';
- **Laser wavelength (nm)** and **Electronic broadening (eV)** (§ 3.3), where
  the Raman comes from SIESTA's optical calls;
- **Active above … of the strongest** — the share of the strongest real
  mode's strength a mode is called active above. It shows wherever a mark
  is drawn: a channel whose
  strengths the file stores (PySCF's), SIESTA's infrared view, and SIESTA's
  optical calls (for its Raman view's marks once a laser is applied). Left
  empty, the box shows the default greyed — a ten-thousandth, served with the
  page's constants (`constants.default_relative_threshold`) — and the ask carries
  no share; typed, the share is sent as `relative_threshold`. What a share may
  be, its default and the rule that marks each mode are
  [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6;
- **Update**;

and **one line under them**, saying what waits and what the server said, each
part naming its view: *changed — Update to show it*; *Infrared not given:*
and the server's reason; *Raman:* and the Raman's words of § 3.3 — the laser
asked for, *not given:* and the server's reason, or the run's own broadening.

**The three boxes' labels are the export's**: each is its ask's row's
`box` in the kind table — *Laser wavelength (nm)*, *Electronic broadening
(eV)*, *Active above … of the strongest*
([`model/datafiles.md`](?doc=model/datafiles.md) § 5a) — which the page's
template draws each label from, so the bar, the export's sentences
(§ 3.3) and the load route's refusals of what it is asked name each box by
the same words — *the Active above … of the strongest box is a share of
the strongest real mode's strength, between 0 and 1*, never the request's
key; the animation's *Temperature … K* box (§ 4.1) likewise, its label the
load route's (`blueprints.spectra.TEMPERATURE_BOX`), which the template
draws.

A control shows only where the result has its choice; a result with none
shows no bar. **A change asks nothing until *Update***: the line says
*changed — Update to show it*, the button is enabled only while the bar
differs from the choices shown, and the chart, the table, its notes, the run
summary and the Methods paragraph keep showing the view they name.
**The page applies no rule of its own** *(the user, 2026-12-02: "Server
decides")*: *Update* sends the bar as typed — each box's number, an empty
box nothing — to the load route (§ 6) **under the page busy fence**
([`web/ui-contract.md`](?doc=web/ui-contract.md) § 10): the whole window
covered, the reason *Updating the spectrum…*, and Cancel aborting the ask,
the view on screen kept as it was. What a value may be is the server's to
say: a vector of zeros, a wavelength or a width that is no positive number,
a share not between 0 and 1 are refused by the route, and the line says the
refusal in the server's words (`activity.read_share`,
`spectra.infrared.read_ask`, `spectra.raman.read_ask`); the one thing said
before any ask is a box holding what the browser cannot read as a number at
all, which no ask could carry. The answer redraws the strengths — the
chart, the table, the notes, the summary, the Methods paragraph — and
nothing else, the file being the same; a view the result could not give is
said on the line, in the server's words. The choices are committed when the
answer lands: cancelled, or answered with a refusal of the whole ask, the bar
still reads *changed*, and nothing it holds is asked by a later load.

**The choices *Update* applied are what every later load asks**: the
2-second follow of a running result (§ 7) never takes the fence and asks
with them, never with a change not yet applied, and they are what is
remembered (§ 7). The animation's temperature (§ 4.1) is not in the bar: it
shapes the animation, not a strength, and asks as it changes.

**From the share to each number's mark** — the page's side; the rule itself
is [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6's:

```mermaid
flowchart TD
  BOX["Active above box"] -->|"left empty"| DEF["greyed: the default, 0.0001, no share sent"]
  BOX -->|"a share s typed, then Update"| ASK["the load asks relative_threshold = s"]
  DEF --> LOAD["POST /api/spectra/load"]
  ASK --> LOAD
  LOAD --> RULE["the activity rule, engines/vibration.md section 6.6"]
  RULE --> M1["each mode: its own ir_active and raman_active"]
  RULE --> M2["the infrared view: each mode's ir_active, and its cut"]
  RULE --> M3["the Raman view: each mode's raman_active, and its cut"]
  M1 --> SHOWN["each mode's marks as shown: a view's where one is shown, else its own; activity_class the two make"]
  M2 --> SHOWN
  M3 --> SHOWN
  SHOWN --> CELL["IR and Raman cells: the number, then inactive where the mark is false"]
  SHOWN --> RUG["the rug's colours"]
  M3 --> NOTE["the Raman note ends with the cut's words"]
  CELL --> CSV["the table's CSV: mark columns named with share_s"]
  M3 --> EXP["Export with a laser applied: the Raman view's verdicts at s"]
```

The marks at a hundredth on the carried methanol (§ 1.1), as the load route
serves them — the file itself untouched, its stored marks the default's:

```python
>>> r = load("methanol", relative_threshold=0.01)["results"]
>>> r["relative_threshold"]
0.01
>>> [(m["index_1based"], m["ir_intensity_km_mol_words"]) for m in r["modes"] if m["ir_active"] is False]
[(4, '0.795')]
>>> [(m["index_1based"], m["raman_activity_a4_amu_words"]) for m in r["modes"] if m["raman_active"] is False]
[(2, '1.08')]
>>> {m["index_1based"]: m["activity_class"] for m in r["modes"] if m["activity_class"] != "both"}
{2: 'ir-only', 4: 'raman-only'}
>>> refused = client.post("/api/spectra/load", json={"path": str(result("methanol")), "relative_threshold": 1.5})
>>> said = refused.get_json()
>>> refused.status_code, said["kind"], said["ask"], said["error"]
(400, 'ask', 'relative_threshold', "the Active above … of the strongest box is a share of the strongest real mode's strength, between 0 and 1 -- a ten-thousandth by default -- not 1.5")
```

Mode 4's infrared (0.795 km/mol) and mode 2's Raman (1.08 Å⁴/amu) lie under a
hundredth of their channel's strongest (124 km/mol, mode 1; 152 Å⁴/amu,
mode 9), so their cells read *0.795 inactive* and *1.08 inactive*; at the
default every mode of both channels is active.

## 3. The views of one mode

Under the chart sit **tabs — Modes table and Electronic structure, the
selected mode's views, and Thermochemistry, the whole run's** (once the result
carries its grid) — and **beside the chart and the tabs, in a column of its
own, the mode's animation** (§ 4), held at the top of the pane while the page
scrolls, so the mode picked — from a stick or a row — stays in view
*(the user, 2026-11-19)*. The column is there once a mode can be shown — a
run followed before its frequencies land keeps the whole width — and its
end (the help, when open) is reached with the end of the page. A card too
narrow for two columns stacks the animation between the chart and the
tabs; from there to a wide one, the modes table scrolls sideways inside its
own box when its columns do not fit.

**Selecting a mode never switches tab.** Every view updates underneath and you
stay where you were looking. A chart in a tab takes its size from its box, and
a box in a hidden tab has none — so a chart sees its box come back by itself
when its tab opens ([`web/results.md`](?doc=web/results.md) § 1.3, *One Plotly
box*).

The **Modes table** is a table of every vibrational mode, one row each:

- **its columns** — its number, frequency, Raman activity, IR strength,
  whether it is imaginary, and whether the probe — PySCF's orbital energies
  along the mode (§ 3.1) — ran on it (*ES?*, electronic structure); then
  four of the probe's numbers, each served by the load route: the HOMO, the
  LUMO and the gap at the equilibrium, and the gap's shift over the mode's
  state, `—` where the probe's marks leave a number out;
- **sorting and choosing** — you can sort and filter it, export it to CSV,
  and click a row to select a mode; each column's header is a button that
  sorts by it, and the modes are one list of choices — one tab stop, the
  arrows moving, Enter selecting the mode
  ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 4.1);
- **a column whose number needs its method said is named short, with a
  mark, and the mark's note sits under the table** *(the user,
  2026-10-28)*: the infrared *IR\**, the charge a mode moves *Charge
  moved†* (§ 3.2), SIESTA's Raman at a laser *Raman strength‡* and its
  static value *Raman strength, static§* (§ 3.3). Each note says what the
  number is, how it was computed, and the view it was computed for, in the
  view's own words; a note shows while its column carries a view's
  numbers. The notes are part of the table — always visible, never a
  tooltip — and the CSV keeps its full column names (§ 3.2), which scripts
  read;
- **each channel's mark beside its number** *(the user, 2026-11-30)*: an
  IR or Raman cell whose channel's mark is false reads its number and
  *inactive* after it, the number never hidden or rounded away. Every
  number a mark stands beside is in the words the load route serves beside
  it (`<key>_words`, which [`web/web-api.md`](?doc=web/web-api.md) § 5a
  names — exactly three significant figures), in the cell and in the
  filter, which matches the mark's word too, and a mode's state
  where its Raman cells show one (§ 3.3); a true mark, or none, adds no
  word. The mark is the one the load route serves for what the cell shows —
  a view's where one is shown (the infrared view's `ir_active`, § 3.2; the
  Raman view's `raman_active`, § 3.3), else the mode's own at the share
  applied (`ir_active`, `raman_active`, PySCF's;
  [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6) — served with
  each mode as its `ir_active` and `raman_active`, the marks its rug class
  is made of too (§ 2.1), which the cells, the filter and the CSV read:
  the page chooses and judges nothing;
- **each strength's cell shaded by its share of the strongest of its
  column** *(the person, 2026-12-15)*: an infrared or Raman cell of a view — the infrared
  view (§ 3.2), the Raman view or the table across the stages (§ 3.3) — is
  tinted with its channel's hue by the share served with its number
  (`relative`), light to dark, never past 40 % of the hue, so its text
  keeps 4.5:1 on every shade, the picked row's included; a cell with no
  view is not tinted. The hues are the page's (`--channel-raman`,
  `--channel-ir`, `tokens.css`); the chart holds the same two in its own
  stylesheet ([`web/spectrumchart.md`](?doc=web/spectrumchart.md));
- **the CSV** writes each number a mark stands beside as served,
  unrounded — a value is a value — and its channel's mark beside it,
  `true`, `false` or empty where none was given, its column named as the
  channel's — a view's words where a view is shown (§ 3.2, § 3.3) — and
  the share it was taken at: `ir_active_relative_threshold_0.0001` and
  `raman_active_relative_threshold_0.0001` on PySCF;
- **the columns follow what the run asked and what its route computes,
  never its data** — the infrared's asked as the load route answers it
  (`infrared_asked`), for the column, the CSV, the sentence and the summary
  alike (a SIESTA run asked for its infrared states its charges, § 3.2,
  § 9b.3). A column for a strength the run asked for stays in the header
  and its cells fill in as the numbers land; one the run did not ask for
  (*Compute IR*, *Compute Raman* off, on either engine; the probe at
  *Mode selection* `skip`, its *ES?* column and its four numbers) or its
  route cannot compute — the probe's columns on SIESTA, its Raman where it
  was asked and no optical call ran — is not shown, nor exported to CSV
  (§ 9b.3).

### 3.1 The level diagram — and why it has to zoom

On the Electronic structure tab, a selected mode the probe ran on draws a **molecular
orbital correlation diagram**: the same levels at the probe's *nodes* —
the geometries along the mode it computed at, the Gauss–Hermite frames of
the mode's thermal state at the probe's temperature: three by default,
$-\sqrt3\,\sigma$, $0$ and $+\sqrt3\,\sigma$, weighted ⅙, ⅔ and ⅙, $\sigma$
the mode's spread at that temperature
([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4) —
with **every orbital joined across them**, so the eye
follows one level rather than comparing separate stacks of dashes. **The
horizontal axis is the coordinate**, $Q$ in amu½·Å, each stack at its node's
own value, so five or seven nodes stand where they are along the mode.

What it draws, on the carried methanol's C–O stretch (mode 3, 1107.89 cm⁻¹),
probed at 300 K and three nodes — the probe's record as the load route serves
it (§ 1.1), the energies in eV as the page converts them:

```python
>>> r = load("methanol")["results"]
>>> ev = r["constants"]["hartree_ev"]
>>> p = r["modes"][2]["probe"]
>>> p["temperature_k"], [round(q, 4) for q in p["q_amu12_ang"]], [round(w, 4) for w in p["weights"]]
(300.0, [0.0, 0.2147, -0.2147], [0.6667, 0.1667, 0.1667])
>>> h = p["homo_index_in_window"]
>>> [(round(row[h] * ev, 4), round(row[h + 1] * ev, 4)) for row in p["mo_energies_eh"]]
[(-7.2795, 1.4193), (-7.333, 1.4458), (-7.1739, 1.3472)]
>>> round(p["shift_eh"][h] * ev * 1e3, 2), round(p["gap_shift_eh"] * ev * 1e3, 2), round(p["harmonicity"], 4)
(8.67, -16.28, 1.0124)
>>> p["said"]
['the outer nodes move an atom by at most 0.0575 Å', "the straight-line move of mode 3 stretches C–H (atom indices 0 (C), 2 (H)) by 0.0015 Å beyond its first-order change at node 2 of 3, 0.02 times that bond's zero-point width (0.0765 Å)"]
```

| node | $Q$ (amu½·Å) | weight | HOMO (eV) | LUMO (eV) |
|---|---|---|---|---|
| the equilibrium | 0 | 2/3 | −7.2795 | 1.4193 |
| $+\sqrt3\,\sigma$ | +0.2147 | 1/6 | −7.3330 | 1.4458 |
| $-\sqrt3\,\sigma$ | −0.2147 | 1/6 | −7.1739 | 1.3472 |

The diagram joins each orbital's three dashes. As the C–O bond lengthens
(at $+\sqrt3\,\sigma$, 1.479 Å against 1.407 Å — which side lengthens it is
the mode's sign, which one rule fixes:
[`engines/vibration.md`](?doc=engines/vibration.md) § 4.5) the
HOMO falls and the LUMO
rises; as it shortens they move the other way, and further. Averaged over the
300 K state, the HOMO sits 8.67 meV above its equilibrium level and the gap
is 16.28 meV narrower; the stretch is near-harmonic — its *harmonicity*,
the energy its motion costs against the harmonic one at the same spread, is
1.0124, where a harmonic mode reads 1. The soft torsion, mode 1,
reads otherwise: its two outer nodes are mirror images, so every slope is
zero and each level is marked `noise`; its harmonicity is 4.79, and its outer
nodes stretch the O–H bond past that bond's zero-point width:

```python
>>> p1 = r["modes"][0]["probe"]
>>> p1["marks"][h], round(p1["harmonicity"], 2)
('noise', 4.79)
>>> p1["said"][1]
"the straight-line move of mode 1 stretches O–H (atom indices 1 (O), 5 (H)) by 0.0929 Å beyond its first-order change at node 2 of 3, 1.36 times that bond's zero-point width (0.0682 Å): more than that width, so the nodes leave the harmonic picture there, in 2 of 3 nodes"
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
source of truth for every chart ([`web/results.md`](?doc=web/results.md) § 1.3,
*One Plotly theme*).

Beside the diagram sits a **panel of numbers**, grouped by the question each
answers — where the levels sit (the HOMO, the LUMO and the gap at the
equilibrium), how they move over the state (the HOMO's and the LUMO's average
shift and the gap's), and how strongly the mode couples (each frontier
level's slope along $Q$; its coupling $g_\nu$, the slope times the mode's
zero-point amplitude, an energy; its Huang–Rhys factor $(g_\nu/\hbar\omega)^2$;
and the mode's harmonicity — what each means:
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.6) —
**each number served by the load route** (`/api/spectra/load` serves each
probed mode's `probe`, `vibration.Probe.to_wire`): the page converts hartree
to eV for display and computes nothing else. A number the probe's marks leave out is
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

#### A third, run-level tab: Thermochemistry

Beside the two per-mode views sits a tab that appears when the results carry a
`thermo` block ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.7):
the headline numbers with the regime sentence, curves over the deck's
temperature grid, and the decomposition bar at the headline temperature. The
**deck computes, the viewer draws, and the viewer derives nothing**: the
electronic reference is the file's own equilibrium energy — PySCF's SCF
energy; SIESTA's route carries none, and its numbers are vibrational
contributions alone ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 4.7). **The labels follow the regime** — RRHO is the rigid-rotor,
harmonic-oscillator model, ZPE the zero-point energy:

| `thermo.regime` | the headline | the curves | the bar |
|---|---|---|---|
| `rrho` — PySCF, nothing held | $T$, $P$, ZPE, $H - E_{\mathrm{elec}}$, $S$, $G - E_{\mathrm{elec}}$ (kcal/mol), *full RRHO* | $H - E_{\mathrm{elec}}$, $G - E_{\mathrm{elec}}$, $T\,S$ | ZPE · $U_{\mathrm{vib}}$ · translation + rotation + $pV$ · $-T\,S$ · $G - E_{\mathrm{elec}}$ |
| `vibrational-only` — atoms held, and every SIESTA result | $T$, ZPE, $\mathrm{ZPE} + U_{\mathrm{vib}}$, $S_{\mathrm{vib}}$, $F_{\mathrm{vib}}$, *vibrational contributions only* — no pressure, which enters only the gas-phase translation | $\mathrm{ZPE} + U_{\mathrm{vib}}$, $F_{\mathrm{vib}} = \mathrm{ZPE} + U_{\mathrm{vib}} - T\,S_{\mathrm{vib}}$, $T\,S_{\mathrm{vib}}$ | ZPE · $U_{\mathrm{vib}}$ · $-T\,S_{\mathrm{vib}}$ · $F_{\mathrm{vib}}$ |

The writer's own `thermo.note` says what the numbers are good for and where
they stop, beside them. The viewer recovers nothing from the grid: a $k_BT$
the vibrational sums do not contain would shift both regimes' curves and keep
a bar from summing to its total; no pressure is printed over results no
pressure entered. The thermo tab stays hidden until the run's
thermochemistry is in the file.

#### The phase indicator

**The phase indicator** has five dots, each drawn as the load serves its
phase (`phases`, § 7) — *running* where the phase is underway, else what the
result holds of it, *complete*, *not requested* or *empty* — by the one door
of [`engines/vibration.md`](?doc=engines/vibration.md) § 4.9
(`spectra.results.phases_of`, from the result and its run's state); the page
works none of it out:
**Relaxation** (`phase_relaxation`) and **Frequencies**
(`phase_frequencies`), always shown — Relaxation reading *not requested*
where the structure was stated already relaxed; and **Raman**
(`phase_raman`), **Infrared** (`phase_ir`) and the probe — the page's dot
*Per-mode ES* (`phase_es`), each hidden where the run did not ask for it — *Compute
Raman* or *Compute IR* off, the probe at `skip` or on SIESTA.

### 3.2 The infrared of a SIESTA result — the free atoms'

A SIESTA result whose force-constant run printed its charges (`partial_charges`,
[`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ②) carries what
its infrared is made of: every atom's charge at every step. **The infrared
is the free atoms'** — the atoms the vibration moved, the system the person
declared by what they freed; the held atoms are not in it *(the user,
2026-10-28)*. No set
of atoms is chosen anywhere — not on the page, not by the server, not in a
script. For a free molecule, nothing held, the free atoms are the molecule.
What another set of atoms would give is measured, for information, in
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 2.5; how the strength is derived, its § 2.

**It is shown when the result opens**: the server works the view out at every
load, at the choices the bar applied (§ 2.1) — before any is applied, light
along z and Hirshfeld charges. The two are the person's, made in the bar:

- **Light along** — x, y, z or *a vector…*: the direction of the light's
  field, z until the person picks another *(the user, 2026-10-24)*. The
  axes and the one taken unasked are the view's own, which the Results
  tab's partial renders the choice from (`spectra.infrared.DIRECTIONS`,
  `DEFAULT_DIRECTION`), so the bar offers what the load route reads. A
  vector is three numbers in three boxes — starting at the default
  direction's, the view's own (`DIRECTIONS[DEFAULT_DIRECTION]`, 0, 0, 1),
  and put back after a reload as they were typed — of which only the
  direction counts — the server normalises it, and three numbers not all
  zero, each by the one reading of a number (`units.finite_number`), is the
  one rule (`spectra.infrared.read_ask`); typed otherwise, *Update* says
  the server's refusal on the bar's line. Any direction costs nothing
  more: the run gives each mode's dipole change whole, and a direction is a
  dot product with it. The direction is named one way everywhere — every
  note, the summary, the CSV's column and the Methods paragraph — in the
  words the view serves (`direction_words`, `spectra.infrared.direction_words`):
  an axis by its name, a vector by its normalised components to three
  decimals (*along (0.707, 0.707, 0)*), the CSV's column its numbers joined
  by `_`. **A result with no held atom has no direction to ask**: its
  molecule is free and tumbles, so its strength is the orientation average
  ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 2.3) — *Light along* is not shown, and the view is named *averaged over
  orientations* (`infrared_orientation` `free`);
- **Charges: Hirshfeld | Voronoi** — the partition *(the user,
  2026-10-24)*, **Hirshfeld** unless the person picks
  Voronoi — the choices SIESTA's table of partitions holds, by its words
  (`siesta_grammar.CHARGE_PARTITIONS`), the view's default selected, as
  the partial renders them; a view names its partition in those words
  (`partition_words`) — and **under the table, always visible, the explanation** — the
  last of the table's notes (§ 3), not a tooltip:

  > **Charges** — the infrared comes from the electric charge on each atom.
  > The calculation gives the electrons spread over the whole structure, not
  > atom by atom, so they have to be split among the atoms by a rule;
  > Hirshfeld and Voronoi, the rules offered here, give different numbers.
  > Hirshfeld is the default because its split changes smoothly as the
  > atoms move, which the calculation needs. *More — the method.*

  the rules named by SIESTA's table's words and the default with its
  reason the view's own (`CHARGE_PARTITIONS`, `DEFAULT_PARTITION`,
  `DEFAULT_PARTITION_WHY`), as the partial renders them; its last words a
  link to
  [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md),
  whose § 1a explains the two in full.

The load route answers `infrared` — per mode the strength along the
direction, $A(\hat e)$ in km/mol, its mark at the share applied
(`ir_active`, § 2.1), and the charge the mode moves into or out of the free
atoms — and the view's `cut`, the line its marks were drawn at, all from one
function, `spectra.infrared.infrared_view_of`
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ②; a script asks
the same view with `postprocess.infrared_view`,
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 3). On the carried CO₂ (500 Ry), its carbon held (§ 1.1):

```python
>>> r = load("CO2")["results"]
>>> r["infrared_source"], r["infrared_orientation"]
('charges', 'held')
>>> ir = r["infrared"]
>>> ir["atoms_label"], ir["atoms"], ir["direction"], ir["partition"]
('the free atoms', [0, 1], [0.0, 0.0, 1.0], 'hirshfeld')
>>> [(m["index_1based"], m["intensity_km_mol_words"], m["ir_active"]) for m in ir["modes"]]
[(1, '2.18e-16', False), (2, '4.87e-15', False), (3, '216', True), (4, '0.000843', False)]
>>> ir["cut"]["words"]
'IR-active above 0.0216 km/mol, a ten-thousandth of the strongest; the widest gap among the strengths, 11.2 decades, lies between 0.000843 and 4.87e-15 km/mol'
>>> x = load("CO2", infrared={"direction": "x", "partition": "voronoi"})["results"]["infrared"]
>>> [(m["index_1based"], m["intensity_km_mol_words"], m["ir_active"]) for m in x["modes"]]
[(1, '0.602', True), (2, '5.32', True), (3, '1.37e-16', False), (4, '1.54e-17', False)]
```

The molecule lies along z. Mode 3, the antisymmetric stretch, is the one
band along z; along x the bends (modes 1 and 2, one frequency) absorb
instead, only their sum fixed — which mode is which,
[`engines/vibration.md`](?doc=engines/vibration.md) § 1.5; why, and why the
two partitions differ,
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 2.3.

**The page computes nothing**: the modes table shows the strength and the
charge moved in their columns, the chart's infrared lane draws the strengths
(§ 2), and the CSV export follows the table. **A view is named one way
everywhere** — the free atoms with their count, the direction, the
partition, in that order (*the free atoms (2), along z, Hirshfeld*):

| where | a held result's charges view | a free molecule's |
|---|---|---|
| the column and its note under the table (§ 3) | *IR\* (km/mol)* and *Charge moved† (e/(amu½·Å))*, each note as below | *IR\**, its note *infrared light, averaged over all directions, as for a freely tumbling molecule*, no held atoms to name |
| the run summary | *from the run's charges — the free atoms (2), along z, Hirshfeld* | *from the run's charges — the free atoms (n), averaged over orientations, Hirshfeld* |
| the CSV's columns | `ir_km_mol_along_z_hirshfeld`, its mark's `ir_active_along_z_hirshfeld_relative_threshold_0.0001` (§ 3), `charge_moved_e_per_amu12_ang_hirshfeld` | `ir_km_mol_averaged_hirshfeld` |
| the Methods paragraph's sentence | names the free atoms; the molecule held, in one orientation: three times the orientation average a free molecule's infrared reports | names the free atoms; that average itself |
| the chart's lane | *IR absorption* — the lane names the quantity, the column's note the view | the same |

A held PySCF result's infrared view, from its stored dipole change, has the
CSV column `ir_km_mol_along_z` (below). The two notes, on the carried CO₂:

> \* **IR** — how strongly this vibration absorbs infrared light polarized
> along z. It is the square of how much the free atoms' (2) dipole along z
> changes as the vibration moves them, the dipole built from each free
> atom's Hirshfeld charge. Held atoms are not counted. Zero means light
> along z does not see this vibration.
>
> † **Charge moved** — how much electric charge the free atoms gain or lose
> as this vibration moves them, per unit of vibration (Hirshfeld charges).
> Positive: they lose electrons. Negative: they gain electrons.

**A lane whose values hold no band** — its strongest real value at or
below the infrared band floor, the strength below which a channel holds
*no band*, every value a leftover, as for a dipole the direction cannot see
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6 defines both) —
draws no band and says the rule's word, *no band* (the view's `band`;
[`web/spectrumchart.md`](?doc=web/spectrumchart.md)): the page judges no band floor,
and no mode is ranked; the rug's colours are § 2.1's, the view's marks its
cells' (§ 3).

The two choices are remembered with the other view preferences (§ 7) and
sent with every load — the first load of a page included, once the
remembered choices are read. A result that cannot answer them — a partition
it does not state — loads all the same, the server's reason on the bar's
line; an ask that is no ask at all — another key, a value of another kind, a
direction or a partition the server does not know — is refused (§ 6); a
remembered choice refused so is said on the bar's line and its default
asked instead — the direction or the partition alone, the other kept
(§ 7). A SIESTA result that
states no charges shows no infrared choice, and one line in the bar's place
says why, in the server's words from the result's own facts and its run's
state (`infrared_absent`, `spectra.infrared.no_charges_reason`): the run has
not computed its infrared yet — only where its phase is underway or still to
come, as the one door answers it
([`engines/vibration.md`](?doc=engines/vibration.md) § 4.9); *Compute
IR* was off; or the run recorded none, its log saying why — a run stopped
before its infrared too, as case 4 says it (§ 2). The run summary's infrared line says the same case:
*not requested* only where the run asked for none.

**A PySCF result's infrared is its own** — the whole system's dipole change,
every atom's, the held ones' included, computed by PySCF
([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6) — and the same held-or-free rule decides its
column *(the user, 2026-10-24)*: nothing held, the file's
`ir_intensity_km_mol`, the orientation average, and no direction to choose —
the bar's share its one control (§ 2.1); atoms held, *Light along* in the
bar — no partition — and the column the strength along that direction, a
view from the vector the file keeps (`dipole_derivative_d_per_ang_amu12`),
named *IR\* (km/mol)*, its note saying it plainly:

> \* **IR** — how strongly this vibration absorbs infrared light polarized
> along z. It is the square of how much the whole system's dipole along z
> changes as the vibration moves it, held atoms included, as PySCF computes
> it. Zero means light along z does not see this vibration.

### 3.3 The Raman of a SIESTA result, at a laser

A SIESTA result whose Raman route is `optical` — its optical calls ran
([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2) —
offers two boxes in the bar above the chart (§ 2.1). **The Raman's light
direction is the run's own**, set before the run on the Spectrum tab's
SIESTA form (*Light along*, under *Raman*, § 5); the bar's *Light along*
changes only the infrared. The two boxes:

- **Laser wavelength (nm)** — empty until the person types one, with 532,
  633 and 785 nm offered: the strength depends on the laser, so no number is
  shown before one is applied, and the Raman lane says *type the laser's
  wavelength — the strength depends on it* in the chart's attention colour —
  as it says every reason the server gave no strength, *not given: …*, the
  bar's line saying the same in its warning tone — so a
  chart drawn at no laser says so at a glance; once one is applied, the lane
  names it in its top-right corner, *laser 633 nm*, in the chart's ink, on
  screen and in the chart's exported image
  ([`web/spectrumchart.md`](?doc=web/spectrumchart.md) § 6.2) *(the user,
  2026-12-07: "when none was set, it is clear (with some colored message), and
  when one is selected it is also displayed with some normal color on the
  corner")*;
- **Electronic broadening (eV)** — the width the absorption spectrum is
  smoothed to before the polarizability is taken: empty for the run's own
  (`Optical.Broaden`), which the bar's line says once a view is
  shown — *the run's own broadening: 0.027 eV*, six significant digits
  rounded up, so that typed back it is never narrower — and refused below
  it. It is not the chart's *Lorentzian FWHM (cm⁻¹)*, the lines' width on
  the frequency axis.

A box holds a positive number or nothing — the server's rule
(`spectra.raman.read_ask`); typed otherwise, *Update* says the server's
refusal on the bar's line.

*Update* asks the load route again with the two (§ 2.1, § 6), and the server
answers `raman`, the view, from `spectra.raman.raman_view_of` (a script asks
the same view with `postprocess.raman_view`,
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 3). **The page computes nothing**: the modes table's Raman column shows
$R(\hat e)$ at the laser, *Raman strength‡ (Å⁴/amu)*, with the static value
beside it, *Raman strength, static§ (Å⁴/amu)*, their notes under the table
(§ 3) naming the view — the static one the width, not the laser, since it
reads the smoothed spectrum and no laser. On the carried CO₂ (500 Ry,
§ 1.1) at 633 nm:

```python
>>> r = load("CO2")["results"]
>>> r["raman_step_words"], "raman" in r, r["bands"]
("half of each mode's zero-point amplitude", False, {'ir': None, 'raman': None})
>>> rv = load("CO2", raman={"excitation_nm": 633})["results"]["raman"]
>>> rv["broaden_words"], rv["run_broaden_words"], rv["direction_words"]
('0.027', '0.027', 'z')
>>> for m in rv["modes"]:
...     print(m["index_1based"], m["strength_laser_a4_amu_words"], m["strength_static_a4_amu_words"], m["raman_active"], m["state"])
1 7.08e-18 5.03e-18 False finished
2 6.63e-16 5.37e-16 False finished
3 0.000168 0.000136 False finished
4 45.3 36.6 True finished
>>> rv["cut"]["words"]
'Raman-active above 0.00453 Å⁴/amu, a ten-thousandth of the strongest; the widest gap among the strengths, 11.4 decades, lies between 0.000168 and 6.63e-16 Å⁴/amu'
>>> rv["band"]
{'found': 'gap', 'holds_a_band': True}
>>> load("CO2", raman={"excitation_nm": 633, "broaden_ev": 0.001})["results"]["raman_said"]
"a broadening of 0.001 eV is narrower than the run's own, 0.027 eV (Optical.Broaden) -- the narrowest there is"
```

Before a laser the result loads with its step's words and no view; the file
stores no SIESTA strength, so neither channel has a band of its own
(`bands`) — the views bring theirs. At 633 nm only mode 4, the symmetric
stretch (both C–O bonds lengthening together), scatters: 45.3 Å⁴/amu (36.6
static). Mode 3's 0.000168 — the antisymmetric stretch, one bond shortening
as the other lengthens — is the slight mixing of the two stretches, under
the cut; the centre of inversion leaves the bends nothing. The table's two notes read, composed by
the page around the words served above:

> ‡ **Raman strength** — how strongly this vibration scatters laser light of
> 633 nm polarized along z. It is the square of how much the structure's
> polarizability along z changes as the vibration moves it, from SIESTA's
> optical calculation with the atoms pushed slightly each way — by half of
> each mode's zero-point amplitude — the absorption spectrum smoothed by
> 0.027 eV. Raman-active above 0.00453 Å⁴/amu, a ten-thousandth of the
> strongest; the widest gap among the strengths, 11.4 decades, lies between
> 0.000168 and 6.63e-16 Å⁴/amu — a
> mode below the cut reads inactive beside its number.
>
> § **Raman strength, static** — the same, in the limit of zero light
> frequency, so it does not depend on the laser (absorption spectrum
> smoothed by 0.027 eV). When this limit is meaningful:
> [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.1.

**Each mode's verdict, and the cut** — served by the load route with the
view ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2):

- the *Raman strength‡* cell carries the view's mark as § 3 draws every mark
  — a value is a value: each number of a view, the static one too, in the
  words the server sends beside it (`strength_static_a4_amu_words` beside
  the laser's `strength_laser_a4_amu_words`); a mode with no verdict — a
  side not done, or no real mode's strength to judge by — no word; the
  static column takes no verdict;
- the verdicts are taken at the share the bar applied — *Active above … of
  the strongest* (§ 2.1) — which the cut's words name;
- the ‡ note ends with the cut, in the server's words (`cut.words`) — the
  line, a share of the strongest, and the widest gap among the strengths
  beside it, or why there is no band or no line — and, where a cut was
  drawn, *a mode below the cut reads inactive beside its number*. So a step
  that brought the leftovers near the bands shows as a narrow gap, or as a
  widest gap whose middle lies too high to be taken as the line between
  bands and leftovers — what the test suite's CO₂ gives at its coarser
  150 Ry mesh
  ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 3.2b);
- the note names the step the strengths were taken with.

The table's CSV writes a view's numbers unrounded, as served, and adds its
mark column (§ 3), `raman_active_along_z_633nm_0.027eV_relative_threshold_0.0001`,
and `raman_largest_move_ang`, how far each mode's frames pushed its
most-moving atom. The chart's rug is § 2.1's, so the verdict is the table's
and the note's.

**A mode whose two sides are not both done** reads its state in both
cells, the laser's and the static one — the word the table's filter finds
it by (§ 3) — the reason on hover (*the +δQ side not ended*) — the state of
a run of points' call
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.3) as
the run's calls, read through `continuation.read_run`, answer it now
([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2):

| state | the mode's two optical calls |
|---|---|
| `finished` | both sides done: the strengths and the verdict |
| `failed` | a side ran and ended with an error |
| `not run` | a side the run stopped before reaching |
| `not done` | a side that ran to its end but does not count: its SCF did not converge, or a file it must leave is missing |
| `left out` | a side of a mode the stage's weights left off, its run ended without picking it ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) |
| `not ended` | a side with no result yet, its run still going — the page reads a result in its run alone (§ 7) |

— where the sides differ, the first of *left out*, *failed*, *not run*,
*not done* that either states, else *not ended*: a mode with a side left
out is left out wherever it is shown. A mode no call was made
for — a run planned before every mode was — reads `—`.

The table's CSV names the two columns the same way,
`raman_strength_a4_amu_along_z_633nm_0.027eV` and
`raman_strength_static_a4_amu_along_z_0.027eV` — a PySCF result's stays
`raman_activity_a4_amu`. The chart's lane, named *Raman* for both engines,
draws those strengths with the chart's own line width, and a lane whose
values hold no band says the rule's word for why — `no band`, `no real
strength` — as the load route answers it for what the lane draws: the view's
`band`, else the file's own channel's (`results.bands`); the page judges no
band floor. The run summary's Raman line names the step in its one wording, the
load route's `raman_step_words` (`spectra.raman.step_words_of`), a view
shown or not: before a laser *SIESTA's optical calculation at ±δQ along each
mode computed, pushed by the force-constant displacement, 0.02117 Å for each
mode's most-moving atom — type the laser's wavelength — the strength depends
on it*, or *…pushed by half of each mode's zero-point amplitude — …*; with a
view *…pushed by … ; at 633 nm, broadened to … eV (the run's … eV); ⟨the
cut's words⟩*. Where the result is not *complete* (`run.completeness`, § 7),
the line ends with how its run stands, said beside it in the one wording
the load serves (`run.its_run_words`, `job.its_run_words`): *; its run:
running* for a run still going, *; its run: failed -- ⟨its detail⟩* for one
that ended short of complete. The note's step and cut are the server's words as served, the
page composing the sentence around them. A PySCF result's column stays its
*Raman activity*, the stored tumbling-molecule number — the two quantities
never share a name.

**Every Raman gate reads the result's own record**, on both engines: whether
Raman was asked by `phase_raman` — *not requested* is a run that never asked
— and which way it was computed by `raman_route`, `optical` SIESTA's, which
the load route answers as `raman_optical` (`spectra.raman.has_optical_route`;
the page compares no route word, § 9b.3): the table's columns; and, as the
load serves each phase's standing (`phases`, § 3.1), the phase dots, *all
phases complete* and the running phrase — a phase underway's. A PySCF run still sweeping states `raman_route` `none` until
its sweep ends and its phase `empty`, so it reads as asked and not held yet ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)
§ 8). A view the result cannot give says *yet* only of a Raman underway or
still to come: *the run has not computed its Raman yet*, *no optical call
has finished yet*; a run that ended short of it says so instead — *the run
recorded no Raman (its log says why)*, or its optical call at the equilibrium
in its state ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md)
§ 2). While no view is shown, the chart's Raman lane and the bar's line say
the same words: *type the laser's wavelength — the strength depends on it*,
or *not given:* and the server's reason where it refused the ask
([`web/spectrumchart.md`](?doc=web/spectrumchart.md) § 8.3, `setAbsentWords`). **The Methods paragraph**
gains the view's sentence at load, its citation among the result's keys
(§ 9b.3) — what the sentence says,
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2, *The
Methods paragraph*. The laser and the width are remembered with the other view
preferences (§ 7).

**Export — the calculation's data files.** The calculation's one Export bar,
in the Results tab's top line ([`web/results.md`](?doc=web/results.md)
§ 1.1), offers *NetCDF* or *CSV*, and while a laser is applied it asks for
the Raman view on screen too, at that laser, width and share (the viewer
hands the bar its asks, `ctx.exportAsks`,
[`web/presenters.md`](?doc=web/presenters.md) § 2). The export itself — its
asks, what it writes and refuses — is
[`model/datafiles.md`](?doc=model/datafiles.md) § 5a; which files a
vibration's export holds,
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2. Beside
the buttons the server's sentences say what the export holds without — the
Raman view, where no laser is applied ("… name one (the Laser wavelength
(nm) box) to add CO2.raman.nc"); the steps, where no run's steps are there;
for a calculation with *Refine Raman* stages, that it exports one stage's
run and where the calculation's Raman across its stages is
(`postprocess.raman_stages`, below, or its file where it is written) — or a refusal in its words. A sentence that names a box names it by its label
on the page (§ 2.1). On the carried CO₂ at 633 nm and a hundredth (the route
the bar asks, § 6):

```python
>>> got = client.get("/api/export", query_string={"path": str(result("CO2")), "format": "netcdf", "excitation_nm": 633, "relative_threshold": 0.01})
>>> got.status_code, got.headers["Content-Disposition"]
(200, 'attachment; filename=CO2.vibration-netcdf.zip')
>>> json.loads(got.headers["X-Molbuilder-Said"])
["no CO2.steps.nc: it is made from the runs' own output files, and none of CO2's runs has one with a step in it"]
>>> sorted(zipfile.ZipFile(io.BytesIO(got.data)).namelist())
['CO2.vibration-netcdf/CO2.optical.nc', 'CO2.vibration-netcdf/CO2.raman.nc', 'CO2.vibration-netcdf/CO2.spectra.nc']
```

The carried copy holds no steps to give — why,
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1
says — and the export says so. The modes table's own *CSV*
writes the rows on screen (§ 3), and **each of the viewer's four charts** —
the spectrum, the orbital levels, the thermochemistry over temperature and
its parts — carries its own *Export ▾*: its picture, or the numbers it draws
as `<label>.<chart>.nc` or CSV, through `POST /api/export/chart`
([`web/results.md`](?doc=web/results.md) § 1.2;
[`model/datafiles.md`](?doc=model/datafiles.md) § 5b). A spectrum drawn as
mode positions draws no value, and its *Data* says so.

**A calculation read across its stages** *(the person, 2026-12-09;
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item
5)*. A result that is the first stage's shown run of a SIESTA vibration
with *Refine Raman* stages, or a refinement's run whose force constants are
that run's, is shown with the Raman of the whole calculation at the laser
applied: the load door answers the table beside the result's own view
(`raman_stages`, composed by `spectra.raman_stages`), and each mode's
row is the one of the stage with the finest cutoff that computed it, in the
view's own shape — so the chart, the cells, the marks and the CSV read it as
they read a view. Any other result — a refinement that computed its own
force constants, an older run of the first stage — keeps its own view. **The
merged column is judged once**, by the judgement a view judges its own by
(`raman.judged_raman`): each mode's share of the strongest real mode across
the stages and its mark at the share applied; the run summary's Raman line,
the ‡ note and the Methods paragraph state the table's cut, and the lane
draws its band; the ‡ note names the step and the width as the table below
says — the one value where the stages share it, else each stage's own, the
note under the table naming them — and where the stages differ in either, the
Methods paragraph names each stage's *(the person, 2026-12-20: "one value when
shared")*. A table that cannot be composed is said on the bar's
line. Two columns appear beside the Raman ones, and only
then:

- **Raman from** — the stage and its cutoff each strength is from, every
  other stage's value on hover;
- **Cut lower** — how far that strength moves with its stage's spectra cut
  at 0.45, 0.50 and 0.55 of its cutoff, the largest move, an estimate of
  what the cutoff still leaves out and never a bound, given for each mode the
  merged column marks Raman-active; where the cuts lie at
  or below the molecule's HOMO–LUMO gap or twice the laser's photon energy,
  the server's sentence why on hover (`raman.cut_estimate`; when the estimate
  says something,
  [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 3.1d, *Where the estimate says something*).

A note under the table says the stages in words: each stage's run — and its
run's state where not *complete*, *; its run: …* as the server serves it
(`its_run_words`) — what it
computed to, its step and its width, a refinement's force constants and the run they
came from, a stage listed apart and why (its force constants not the first
stage's shown run's), a molecule's gap, each stage's cuts, and a stage not
shown yet, in the sweep's words (its state said once). The page draws the server's words and numbers — its sentences as
the server's (`dom.codeWords`) — and computes nothing. The CSV carries
`raman_from_stage`, `raman_from_cutoff_ev`, `raman_from_broaden_ev` and
`raman_cut_move`.

**Write the table** *(the person, 2026-12-20: "add the button on the Results
tab too")*. Beside the note under the table, *Write the table* writes the
table as it is shown — at the laser, the width and the share applied on the
bar, from the runs as they stand at the click — into
`<label>.raman-stages.json` in the calculation's folder (`POST
/api/spectra/raman-stages`, § 6): the file `jobset summarize task
--excitation-nm` and a script's `postprocess.write_raman_stages` write, through
one writer ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1,
item 7). No confirm — it is molbuilder's own summary, which no
run reads, and writing it again is how it is brought up to date. A line
beside the button names the file written until the table is drawn again,
and the folder is announced so a list showing it is redrawn
([`web/projects.md`](?doc=web/projects.md) § 2); a refusal is said on the bar's
line, *Table not written: …*. The tab never reads the file back: it
composes the table on every load.

**The step and the width, once or stage by stage.** A *Refine Raman* stage may
set its own Raman step and Optical resolution, so the table is served with
each said once where every merged stage shares it and nothing where they
differ (`alike`), and each merged stage's by name (`each`) — one comparison,
the Methods paragraph's (`raman_stages.said_alike`). Where they are shared,
every place on the page names the one value, as for a single run. Where they
differ, none names one stage's for all:

| where | shared | different |
|---|---|---|
| the run summary's Raman line | *pushed by* the step; *broadened to* the width (*the run's* own beside it) | *each stage pushed by its own step*; *each stage broadened to its own width* |
| the ‡ note's step | *pushed slightly each way — by* the step | *each stage by its own step (Raman from, below)* |
| the ‡ note's width | *smoothed by* the width | *smoothed by each stage's own width (below)* |
| the § note under the table | *smoothed by* the width | *by each stage's own width, below* |
| the bar's line | *the run's own broadening:* the width | *each stage's own broadening, below* |
| the CSV's Raman column names | the width in the name (`…_633nm_0.027eV`) | no width in the name; each row's in `raman_from_broaden_ev` |
| the spectrum chart's Export (`chosen`) | `broaden_ev` the one width | `broaden_ev` each stage's, by name |

On the test suite's CO₂ with a refinement smoothed by 0.054 eV beside the first
stage's 0.027 eV (`tests/test_refine_raman_e2e.py`), the strength column's name
ends at the laser, `…_633nm`, and its rows read `freq`, 20.0, 0.027 or
`refine`, 25.0, 0.054 in `raman_from_stage`, `raman_from_cutoff_ev` and
`raman_from_broaden_ev`.

### 3.4 Each stage's weights — set on the page

*(The person, 2026-12-19: weights "user can change in real time"; 2026-12-20: *Write
weights* rewrites the file whole.)* What the weights mean, and how a run reads them, is
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3; this section is what
the page shows and does.

**Where.** On a SIESTA vibration, the modes table has one weight column for each stage
that plans optical calls and whose modes are the shown result's: the shown result's own
stage; and, where the shown run is one the merged table reads (§ 3.3) — the first
stage's, or a *Refine Raman* stage's — every stage it merges, the first and each
refinement. A displacement sweep's later stage, whose modes are its own, shows its one
column on its own result. The columns show whether or not a laser is applied, and when
every call was left out — the case whose words say to raise a weight. **Each column
speaks of its stage's newest run**, on any of the stage's results, its head naming it
(*freq · run-1*) *(the person, 2026-12-20)*; a stage not launched yet, or whose job has
not planned its calls yet, shows what it will run, its head naming its run (*refine ·
run-0*), or *not launched* where it has none (*refine · not launched*). A stage that gives no column says why in its place — one that lists no mode yet (the first stage launched again cold, before its force constants) says it under its head, with no cell to type in and no *Write weights*; weights that cannot be
composed at all are said on the bar's line, as the merged table's are (§ 3.3).

**Each cell** shows, for its mode and stage, what the load serves
(`results.raman_weights`):

- the **weight** — the number the stage's file gives the mode, or, where the file gives
  it no line, blank, the weight *Raman for* gives it (1 or 0, served for every mode, so a
  cell cleared by typing shows it too) shown faint;
- under it, **what happened to the mode** in the stage's newest run and **its
  place** in what is coming, in the run's words
  ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1,
  item 5 — *done* … *queued*; *next*, *2*, *3*, … or *off*).

**Typing.** A click in a weight cell edits it and never selects the row — a stage with
no cell to type in leaves the click in its place to the row; the follow's
redraw (§ 7) keeps the cell being typed in focused. A cell takes a number from 0, or
blank; anything else is marked and keeps its column's *Write weights* off. A number
typed is the page's until you write or discard it: each redraw draws the table again
with it, a typed cell marked as not written. A file switch or *Reload* drops what is
not written. **Write weights** and **Discard** sit in the column's head, live once a
cell of the column is typed.

**Write weights** asks once, in the app's one confirm (`warningModal.confirm`): *Write N
weights to `<NN>_<stage>/raman-order`? It replaces the file whole — comments typed in
it are not kept. The run reads it before its next call.* — then sends the column as
shown, typed cells and the others as written, a blank as no line
(`POST /api/spectra/weights`, § 6). The server writes the file and answers the column
as read back from it, which the page draws — over any follow's answer that left before
the write ([`web/results.md`](?doc=web/results.md) § 4.2); a refusal is said on the bar's
line, the typed cells kept. The file is written on the machine the page's server runs
on — the job's, where the server runs there; a calculation copied to another machine
runs on the copy's file there.

**The follow.** The page follows while the shown run, or the newest run of any stage it
shows a column for, is live (each stage's `live`, served) — the first stage's finished
result follows its refinement while that runs *(the person, 2026-12-20)*; the status
line then names the run it follows (*following refine · run-1*) (§ 7).

**Sort, filter and CSV** read the cells as shown — typed where typed, else written. The
table sorts by wavenumber or by a stage's weight, a blank sorting at its *Raman for*
weight, the largest first — the order the pick runs them — ties in mode order; the
filter matches a weight, a state and a place as the cells show them. The CSV carries,
for each stage, `weight_<stage>`, `weight_from_<stage>` (*its line*, *Raman for* — the
words served, `results.constants` — or *typed* for a number typed and not written), `state_<stage>` and `place_<stage>`.

**What the page computes**: nothing but the sort. The weights, states and places are
the server's (`raman_stages.weights_of`, over each stage's calls as `jobset status <stage>`
and `postprocess.raman_queue` read them, `continuation.stage_rows`); a cell draws them as
served.

## 4. Clicking a mode — the 3D animation

Click a stick in the chart or a row in the table, and that **normal mode
animates in 3D** in the column beside them (§ 3): the atoms oscillate along
the mode's displacement vectors so you can see which bonds stretch or bend.
This 3D box is **not** MolView — it is **VibrationView**
([`web/vibrationview.md`](?doc=web/vibrationview.md)), a viewer of its own built
for this one job: it runs the oscillation and greys out the held atoms, and
the page reaches it only through its published functions — the result's
structure handed to it as MolView's translator reads it (`geometryOf`,
[`web/molview.md`](?doc=web/molview.md) § 4), never a field of the server's
structure named on this page.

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
open and close left ([`web/vibrationview.md`](?doc=web/vibrationview.md) § 8). That
includes a box still being built when the panel goes. Building it is
asynchronous, so a box that arrives after the panel has gone (its state machine
back at `IDLE`, [`web/results.md`](?doc=web/results.md) § 4.2) is released as it
arrives and never kept.

### 4.1 How big to draw the motion — and why the choice is not cosmetic

The eigenvector fixes the **shape** of the motion: which atoms move, in which
direction, and how far *relative to each other*. It does not fix the **size**.
An eigenvector's overall scale is arbitrary until something sets it, so the
animation is always a shape multiplied by a number, and where that number
comes from is the whole of this control:

$$
\text{atom } i\text{'s swing} \;=\; a \times \mathbf L_i ,
$$

$\mathbf L_i$ atom $i$'s row of an eigenvector, $a$ the size. *Amplitude*
offers **three sizes, and only two of them are physics.**

#### exaggerated — a drawing convention

The eigenvector is rescaled so its largest absolute Cartesian component is 1
(`eigenvector_display`, dimensionless — [`engines/vibration.md`](?doc=engines/vibration.md) § 6.3), and
the *Size* slider states how many ångström that largest component swings
(0.05–3 Å). The default **0.15 Å** is roughly a tenth of a bond length:
visible without looking dislocated. No atom's motion along any axis exceeds
the slider value; an atom moving off-axis swings up to $\sqrt3$ times it —
at 0.15 Å, up to $\sqrt3 \times 0.15 \approx 0.26$ Å (the $\sqrt3$ rule:
[`engines/vibration.md`](?doc=engines/vibration.md) § 6.3).

This is a **visualisation choice and not a result.** Jmol, Avogadro and
GaussView all exaggerate mode animations, for the reason given below —
genuine amplitudes are too small to read on screen. It is the default here
because the first question a person asks of a mode is "which atoms move",
and that is a question about shape: what an animation must get right is the
relative displacement — which atoms move, which way, and how far against
each other *(the user, 2026-09-27: "animation is animation. nothing really
physically true. the relative displacement is what matters")*.

#### physical, zero-point — the molecule at absolute zero

A quantum oscillator is never still: even in its lowest state each mode's
coordinate $Q$ spreads by its **zero-point amplitude**,

$$
Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega} \quad\text{in amu}^{1/2}\cdot\text{Å},
$$

$\omega$ the mode's angular frequency — why, and $Q_{\mathrm{zp}}$ from any
wavenumber, are [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.1. The size is $a = Q_{\mathrm{zp}}$ and the eigenvector the canonical
one, $\mathbf L$ normalised so $\sum_i m_i\lvert \mathbf L_i\rvert^2 = 1$
(`eigenvector_canonical`, in amu⁻½), so atom $i$ swings
$Q_{\mathrm{zp}}\,\mathbf L_i$ ångström. The mass in that normalisation makes the
swing **atom-specific**: a heavier nucleus in the same mode moves as
$1/\sqrt{m}$.

> **Worked size.** At 1000 cm⁻¹, $\sqrt{\hbar/2\omega} \approx 0.13$
> amu½·Å; for a mode on that one atom a hydrogen swings 0.13 Å and a carbon
> 0.037 Å ($0.13/\sqrt{12}$). Hydrogen in a stiff stretch has a zero-point
> RMS around a tenth of an ångström, heavier atoms considerably less — the
> honest picture, not the legible one, which is why both are offered and why
> the export records which was used.

**The tab does not compute this number.** Every mode in the file carries it
as `zero_point_amplitude_amu12_ang`, derived from the one constant in
`constants.py` by the one function both engines write it with, and checked on
read ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.3, § 6.6); the
animation reads it.

Two consequences are visible in the animation: **stiffer bonds move
less**, as $1/\sqrt{\tilde\nu}$, and **heavier atoms move less**, as
$1/\sqrt{m}$ — a hydrogen in a torsion swings tenths of an ångström, a gold
atom in a C–H stretch thousandths (the table by frequency and mass:
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.2). Both are why an honest animation of a stretching mode looks almost
still, and why the exaggerated default exists.

#### physical, thermal — the same thing at a temperature

Above absolute zero the higher levels of each mode are populated too, and the
spread grows to

$$
\sigma = Q_{\mathrm{zp}}\sqrt{\coth x}, \qquad x = \hbar\omega/2k_BT ,
$$

the thermal distribution of one mode
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2). As $T \to 0$, $\coth x \to 1$ and this is the zero-point size exactly —
one formula, not two. The size is $a = \sigma$ at the temperature in the
*Temperature* box (298 K to start, 0–2000 K), the eigenvector the canonical
one. **Served, not computed here**: the load route sends each mode's
`thermal_spread_amu12_ang` at the temperature the tab asks with
(`temperature_k`, from the one function `vibration.thermal_spread_of`); when
the number in the box changes, the tab asks again with it as typed and takes
what it says — the temperature the page's once the answer lands, never
before, the size and the words naming it (*real size at 300 K*) both from
that answer (`results.temperature_k`). One typed while the file is being
loaded — opened, reloaded, or asked again with remembered choices (§ 7) —
waits in the box: once the load's answer is drawn, it is asked as typed. A
temperature the server refuses — below 0 K
(`oscillator.checked_temperature_k`) — is said under the box in its words,
the box named by its label (*the Temperature … K box is a number of
kelvin, 0 or more; got -5*, § 2.1), the one drawn kept. The tab holds no
constant and computes neither size.

**The useful question is which modes it changes.** A mode much stiffer
than $k_BT$ — about 207 cm⁻¹ at room temperature — sits in its ground state
whatever the temperature: it is **frozen out**. So the *Temperature* box is
worth setting for **soft modes** — torsions, librations, metal–ligand
bends, lattice modes — and changes nothing on a C–H stretch. The swing's
factor over the zero-point one, by wavenumber at 298 K and 500 K, is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2's table.

#### Why the two normalisations must never be crossed

The two physical answers use `eigenvector_canonical`; the exaggerated one uses
`eigenvector_display`. **They are not in the same units**, and the amplitude that
pairs with each differs accordingly:

| | eigenvector | its amplitude is in |
|---|---|---|
| exaggerated | dimensionless (max = 1) | **Å** |
| physical | amu⁻½ ($\sum m_i\lvert L_i\rvert^2 = 1$) | **amu½·Å** |

Each pairing multiplies out to ångström of motion — but only within itself.
Feeding a display eigenvector into a physical amplitude, or the reverse, produces
a picture that is wrong **without looking wrong**, which is precisely why the
backend ships two fields, one for each pairing.

For the same reason an **export records which pairing produced it**
([`web/vibrationview.md`](?doc=web/vibrationview.md) § 12.2): the amplitude alone
does not say what it means, so it travels beside its normalisation and neither is
written without the other.

#### Where each piece is computed

The physics is the **tab's**, not the viewer's. VibrationView holds no frequency,
no temperature and no physical constant — it receives a displacement array and a
number and multiplies them ([`web/vibrationview.md`](?doc=web/vibrationview.md)
§ 12.2). `lib/spectra/core.js` takes the amplitude the result states for the
mode (`zero_point_amplitude_amu12_ang`, above) and chooses the eigenvector that
pairs with it.

### 4.2 The sentence under the viewer — which atoms the mode belongs to

Under the 3D box is one line describing what you are watching. On the
carried methanol's C–O stretch (mode 3), drawn *physical, zero-point*, it
reads

> the motion is 42% C, 36% O, 22% H · nothing moves further than 0.033 Å
> from rest, 3% of that atom's bond · real size, at absolute zero

— three parts, each answering a question a bare number leaves open: whose
mode it is, how big it is against a yardstick, and whether the size is real.
(The numbers are served with each mode, the page composing the line around
them, multiplying by the amplitude it draws and setting the move against
the neighbour's distance as a percentage — nothing more *(the user,
2026-12-02: "Server decides")*: the shares are the mode's
`motion_shares(by="element")`;
the move is the pairing's amplitude times the mode's `swing` — how far the
atom that moves most goes per unit of it, `largest_move_per_q` (Å per
amu½·Å, `vibration.largest_move` on the canonical rows; at the zero-point
amplitude, the record's `largest_zero_point_move_ang`) or
`largest_move_per_display` (on the display rows); and the yardstick that
atom's nearest neighbour, `nearest_neighbour_ang` and `nearest_word` —
along each axis the result's engine repeats, a slab's or a junction's, by
its nearest image (`cell.nearest_image`, the bond rule's own reading of a
repeating box), the atom's own copies a lattice step away among them
([`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 2a).)

**"the motion is 42% C, 36% O, 22% H" — whose mode it is.** Each element's
share of the mode, its part of the mass-weighted motion, rounded to a whole
percent, those under 1 % left out:

$$
\text{share of atom } i = m_i\lvert \mathbf L_i\rvert^2 \Big/ \sum_k m_k\lvert \mathbf L_k\rvert^2
$$

This is the mode's **kinetic-energy distribution** over the atoms — a common
way to say which atoms carry a mode (an assignment to bonds and angles uses
the potential-energy distribution over internal coordinates instead). For a
harmonic mode the ratio is the
same at every phase of the oscillation, so it is a property of the mode and
not of the instant you look at it.

> **Why mass-weight it.** Naming the atom that moves furthest would answer
> *hydrogen* almost regardless of the mode: a light atom travels further for
> the same energy. On the carried methanol a hydrogen moves furthest in **all
> 12 modes** — the C–O stretch included, where the hydrogens carry **22 %**
> of the motion. Weighting by mass agrees with the textbook assignments: 42 %
> C and 36 % O for the C–O stretch, 94 % H for the O–H stretch at
> 3823.96 cm⁻¹, and 94 % H for the torsion at 338.09 cm⁻¹ — 74 % of it the
> hydroxyl hydrogen's alone, turning about the C–O bond.

**"nothing moves further than 0.033 Å from rest" — a ceiling, not a
subject.** Every atom in the picture stays inside it. It is measured to *one
extreme* of the swing, so an atom covers twice this between extremes. The
atom concerned is deliberately **not named**, for the reason above.

**"3% of that atom's bond" — the yardstick.** 0.033 Å is a number; "a
thirtieth of a bond" is a picture. The comparison is against that atom's own
nearest-neighbour distance — here a methyl hydrogen's C–H, 1.109 Å — since a
C–H bond is short and an Au–Au contact is long. Beyond 3.0 Å the line says
*nearest contact* rather than *bond*, because calling it a bond would be a
claim rather than a label — the word the load route serves
(`nearest_word`, `web/blueprints/spectra.BOND_LIKE_ANG`), the atom the
mode's most-moving one (`vibration.most_moving_atom`).

**This yardstick reads one move; the bonds are another rule, on purpose.**
Which atoms are bonded — the bonds a mode's frames are checked against, a
script's `v.bonds` and `m.bond_stretches` — is the vibration's bond rule
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1);
the load route serves no bond, no page reading one (the user, 2026-12-02).
The nearest neighbour is right for this sentence — the bond the
moving atom hangs from — and wrong as a list of bonds: methanol's oxygen's
nearest neighbour is its hydrogen and its carbon's a methyl hydrogen, so the
C–O bond would be in no atom's reading, nor any ring C–C of benzene. Each
stays where it is right.

**"real size, at absolute zero" — is it real.** The last part says which size
§ 4.1 draws: *drawn exaggerated*, a drawing convention; *real size, at
absolute zero* or *real size at 298 K*, the two physical settings, which are
measurements. This is the one thing a reader must not get wrong about a
number quoted from this panel.

#### Where the composition is computed, and why there

**Each atom's share in the file, the element sums on the server** — in
`/api/spectra/load`, never in the browser.

The share needs atomic masses, and the browser has none. **The result
states its own** — `equilibrium.masses_amu`, the masses its analysis
weighted by ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.2),
stated by `prep` from `chemistry.atomic_mass`, the name for ASE's IUPAC
standard weights. Typing 118 masses into this program — in Python or, worse,
into JavaScript — would have been a second source of truth that no test
would notice going stale.

**Each free atom's share is the result's own**: `motion_share`, stored
beside the mode it is derived from, checked on read against the one
derivation and worked out again by it
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6; [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 3);
the panel's sums are of those shares — so every result shows the line the
moment it is opened, and a person reads each atom's share from the file
without molbuilder. **The element
sums are a view, made at load**: the mode's own answer,
`m.motion_shares(by="element")` — each free atom's share summed by its
element, its species label's name (`Structure.chemical_symbols` — `Au` for
`Au1`, a label's name taken as written). Grouped another way — by species
label, by region — they are a script's, `m.motion_shares(by="label")` or
`by="region"` ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6), not the panel's.

The sentence is assembled in `lib/spectra/core.js :: _reportSwing`.

### 4.3 A mode's frame set — *Write frame set…*

On the selected mode, **Write frame set…** writes the mode as one
multi-frame structure pair a transport calculation cites, in the state the
person names — the motion toolkit's frame set of one mode
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4,
§ 6), its state asked every time. The dialog offers two states — thermal at
a temperature, or $n$ quanta; what the command line offers is
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6's,
and a script any state, § 2 there. The dialog asks three things and then
where to save:
**the mode's state**, its value, and **three, five or seven frames** — three
by default; five and seven the check on three
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.3). Each state is asked every time — a temperature stated nowhere is never
assumed:

| the state | its fields | the note under them |
|---|---|---|
| **thermal** (the default) | **the temperature** of the motion the frames sample — the junction's, or for a mode pumped at random moments its effective temperature ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2a.1). The box starts at the run's thermochemistry temperature — the result's `thermo.temperature_K` — separate from the animation's (§ 4.1); a result that states none starts it empty, and the dialog does not go on until one is typed | $n$, $\sigma/Q_{\mathrm{zp}}$, the outermost move, the bond line |
| **$n$ quanta** | a whole number of quanta, 0 or more; no temperature | $\sigma/Q_{\mathrm{zp}} = \sqrt{2n+1}$, the outermost move of the $n$-quanta rule, the bond line |

Each state's fields are shown for it alone (the form dialog's `show`,
`lib/dialog.js`).

**The note is served by the load route**, asked at the state the fields hold
(`frameset_state`, § 6): the toolkit's readout for this mode
(`vibration_frames.readout`). It says, in order:

1. the state in its chain's words (the frame set's `assumptions` row's,
   [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5.1);
2. its mean number of quanta (*1 quantum*, *2 quanta*) and its spread against
   the zero-point amplitude;
3. how far the outermost frames move an atom, for the frame count chosen,
   in the frames' own sentence (the readout's `outermost_words`, the mode's
   state's `outermost_move`;
   [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
   § 5), beside this mode's largest zero-point move (the record's
   `largest_zero_point_move_ang`);
4. **what the straight line does to each bond** for that frame count — the
   readout's `straight_line_stretch` line: the largest straight-line stretch
   against its bond's zero-point width, and where it exceeds the width, that
   the frames leave the harmonic picture there, and in how many of them
   ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1)
   — said, never asked to confirm, nothing refused.

**Many quanta are said and asked to confirm** *(the user, 2026-11-24)*: where
the state's quanta put more than 1 eV into the mode — $\langle n\rangle h
c\tilde\nu$, far up its ladder, where the harmonic picture the frames are
drawn from may no longer hold (`vibration_frames.HARMONIC_LIMIT_EV`; a
torsion can leave it well below,
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 7 item 1) — the note says so, and *Next* asks *Write anyway* before the
save (the one confirm, `warningModal.confirm`); a No writes nothing, and
nothing is refused.

A state changed asks the load route again once the typing pauses — the state
in the dialog's own ask alone, never carried on the tab's later loads (§ 7)
— and the note speaks only of the state the fields hold, never of an answer
still on its way. What a state's value may be is the doors' to say
(`vibration_frames.read_state_ask`): a value they refuse — a temperature
below 0 K, a number of quanta that is no whole one — is said in the note in
their words, its box named by its label (§ 2.1) — *the Quanta n box is a
whole number, 0 or more; 2.5 is not one* — the labels the load serves the
dialog, which it draws (`results.constants.frameset_boxes`,
`blueprints.spectra.FRAMESET_BOXES`: *Temperature (K)*, *Quanta n*), and the
write route names them alike; the command line and a script are told in the
doors' own words, *the number of quanta is a whole number, 0 or more; -1 is
not one* (the command line's `--quanta` takes a whole number alone)
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6).
*Next* waits on a state they refused; a field left empty
names no state, and *Next* waits for it. The dialog is anchored at its top and its note never
shrinks while it is open, so nothing under the pointer moves as an answer
arrives ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 11). Each state's
frames are its own Gauss rule, the first — *frame 1 of 3* in the answer —
the relaxed geometry
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4; how
frames are counted, its § 5).

**Then where in the tree to save the pair**: a folder, then the set's name
alone — `mode6` offered for mode 6 — written as `<name>.xyz` and
`<name>.molstruct.json`, the extension added by the save-where question
(`chooseSavePath`, [`web/projects.md`](?doc=web/projects.md) § 5). The page
writes nothing itself: it asks `POST /api/spectra/frameset` (§ 6), which
writes through the toolkit's one function for a mode's set
(`vibration_frames.frameset_from_result`: it reads the result shown in its
run, through the run's folder,
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1 —
and writes the pair by the toolkit's one writer), the state's value beside the mode, the frame
count and the pair. It shows the answer: each frame, named from 1 as every
message names one (*frame 1 of 3*, [`model/atom-index.md`](?doc=model/atom-index.md) § 1, *Frames*), its
$q/\sigma$, largest atom move and weight; the bond check's line
(`straight_line_stretch`, the words the command line prints); the pair's
path; and what the writer said — the bond check's sentence among it where a
straight-line stretch exceeds its bond's width. Which electrode atoms the
frames move is a transport calculation's to say when it cites the set
([`engines/transport.md`](?doc=engines/transport.md) § 2a.9); the writer
checks only its held atoms. The animation's amplitude (§ 4.1) is a drawing
choice and never this input.

The note and the set for the carried methanol's torsion, mode 1, thermal at
300 K, three frames (§ 1.1):

```python
>>> r = load("methanol", frameset_state={"temperature_k": 300.0})["results"]
>>> r["frameset_state"]
{'temperature_k': 300.0}
>>> f = r["modes"][0]["frameset"]
>>> f["state"], f["holds"]
('thermal at 300 K (0.246 mean quanta)', 'it holds 0.2463 quanta on average; its spread is 1.222 times its zero-point amplitude')
>>> {nodes: round(move, 8) for nodes, move in f["outermost_move_ang"].items()}
{'3': 0.40442899, '5': 0.66709446, '7': 0.87571712}
>>> f["straight_line_stretch"]["3"]
"the straight-line move of mode 1 stretches O–H (atom indices 1 (O), 5 (H)) by 0.0929 Å beyond its first-order change at frame 2 of 3, 1.36 times that bond's zero-point width (0.0682 Å): more than that width, so the frames leave the harmonic picture there, in 2 of 3 frames"
>>> topic_dir("P", "structure").mkdir(parents=True, exist_ok=True)
>>> w = client.post("/api/spectra/frameset", json={"path": str(result("methanol")), "mode": 1, "nodes": 3, "temperature_k": 300.0, "out": str(topic_dir("P", "structure") / "methanol-mode1-300K.xyz")}).get_json()
>>> w["path"]
'P/structure/methanol-mode1-300K.xyz'
>>> for line in w["lines"]:
...     print(line)
frame 1 of 3: q/σ +0.0000, largest atom move 0.0000 Å, weight 0.666667
frame 2 of 3: q/σ +1.7321, largest atom move 0.4044 Å, weight 0.166667
frame 3 of 3: q/σ -1.7321, largest atom move 0.4044 Å, weight 0.166667
>>> w["holds"]
'it holds 0.2463 quanta on average; its spread is 1.222 times its zero-point amplitude'
>>> w["straight_line_stretch"]
"the straight-line move of mode 1 stretches O–H (atom indices 1 (O), 5 (H)) by 0.0929 Å beyond its first-order change at frame 2 of 3, 1.36 times that bond's zero-point width (0.0682 Å)"
>>> for line in w["said"]:
...     print(line)
methanol's run does not record the settings it relaxed the structure with (a PySCF run's input records none), so a frame set made from it carries none, and a transport calculation, which takes its settings from that relaxation, cannot cite the set
the straight-line move of mode 1 stretches O–H (atom indices 1 (O), 5 (H)) by 0.0929 Å beyond its first-order change at frame 2 of 3, 1.36 times that bond's zero-point width (0.0682 Å): more than that width, so the frames leave the harmonic picture there, in 2 of 3 frames
```

The torsion turns the hydroxyl hydrogen about the C–O bond; its outer
frames stretch the O–H bond past its zero-point width — said, the set
written all the same (what the numbers mean:
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.6). A PySCF run's deck records no settings it relaxed the structure
with, so its sets carry none, and a transport calculation cannot cite them
until that relaxation is recorded
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1,
*What a set says of its provenance*).

## 5. The standalone tab — from a structure to a description

On `/spectrum-calculation` the page is a short vertical workflow:

1. **Inspect the structure.** The top card is the Structure optimization tab's
   ([`web/tabs.md`](?doc=web/tabs.md) § 3, `lib/structure-card.js`): a **read-only
   MolView** ([`web/molview.md`](?doc=web/molview.md)). Pick a `.xyz`/`.pdb` in the
   Projects sidebar and load it; the card shows the 3D structure plus its atom
   count and formula, read straight off the loaded model. **A reload keeps the
   structure and what the forms hold**, as on the Structure optimization tab:
   the structure as the tab's own draft
   (`spectra:panel`, [`web/workspace.md`](?doc=web/workspace.md) § 2), every part of
   the form in this browser tab (`formSchema.keepInTab`).
2. **Charge and spin.** The chemistry card holds the three fields — *Net
   charge*, *Spin treatment*, *Unpaired electrons* — one setting for both
   engines, drawn once (the kind's charge-and-spin part,
   [`web/form-schema.md`](?doc=web/form-schema.md) § 1.3), and below them the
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
   § 6.2a; the kind's shared part,
   [`web/form-schema.md`](?doc=web/form-schema.md) § 1.3, the charge and spin
   left to step 2). Infrared is on and
   Raman off unless you say otherwise, and Raman is for all modes unless you
   give a range, on both engines
   ([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1). *Raman for*
   is greyed out until *Compute Raman* is ticked, *Raman from* and *Raman up
   to* until *Modes in a frequency range* is chosen — a greyed-out field keeps what
   was typed, and enters nothing (`active_when`,
   [`web/form-schema.md`](?doc=web/form-schema.md) § 1.3). A range is chosen
   before any calculation, so it is the one choice that can be made then:
   a chemist knows where the bands are (2800–3200 cm⁻¹ for C–H stretches),
   and above about 300 cm⁻¹ leaves out a gold junction's many slow modes. On
   PySCF the range narrows nothing (§ 9a.1).
4. **Pick the engine, set its own parameters.** An engine strip — the same
   widget the Structure optimization tab mounts, `lib/tab-strip.js` over
   the shared sheet, one button per engine over its mounted form — offers
   **SIESTA** and **PySCF**, drawn from the tables as every kind's strip is
   (`kind_table.engine_tabs("vibration")`: the engine table's order, each
   engine's word for the kind), the engine that computes in free space
   selected (the route's answer, which the page reads off the strip).
   Both forms are **built from the
   catalogue**, narrowed to (engine, vibration) — the kind's own part per
   engine ([`web/form-schema.md`](?doc=web/form-schema.md) § 1.3) — through the
   same route and the same renderer as the Structure optimization tab, so a parameter is
   defined once and rendered the same everywhere
   ([`engines/template.md`](?doc=engines/template.md) § 6.3; the items each
   engine shows and why are [`engines/vibration.md`](?doc=engines/vibration.md)
   § 3.1). The strip's choice is the **description's engine** — what the
   live checks validate against and what the hand-over sends — and never a
   parameter of the deck. **The structure decides the default**: a structure that
   repeats or continues along an axis switches the strip to the engine whose
   record says it computes in the cell (SIESTA) and says
   why, because PySCF computes a repeating structure as an isolated cluster
   — a note, not a refusal ([`engines/vibration.md`](?doc=engines/vibration.md) § 3.3); a click on the
   strip beats the default. The chemistry card answers for both forms.
   **Each engine's form holds only that engine's own settings**, in the same
   cards, each title naming the engine
   (*SIESTA · Raman*), then each engine's method, convergence targets,
   budget and output files:
   - **SIESTA**: under *Frequencies and mode shapes* its relaxer's settings
     and the *Force-constant displacement*; under *Raman*, *Light along*, the
     optical calculation's settings (*Optical k-point grid*, *Optical
     resolution*, *Optical spectrum cutoff*, *Optical bands*) and **the Raman
     step** — *Raman step*: *The force-constant displacement* (every picked
     mode's most-moving atom pushed by that length) or *A fraction of each
     mode's zero-point amplitude* (the default), with its *Zero-point
     fraction* (½ by default, 0.1 to 1; greyed under the first). How far
     each optical call pushes along its mode, and why it matters for the
     verdicts, is [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1
     (*The Raman step*), and
     [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
     § 3.2b;
   - **PySCF**: under *Frequencies and mode shapes* geomeTRIC's relaxation
     settings; under *Thermochemistry* the pressure; and **the probe**, *Orbital
     energies along a mode*, not tied to Raman — *Mode selection* (§ 9a.1),
     *Explicit modes*, *Probe modes from* and *Probe modes up to*, *Probe
     temperature* (298.15 K by default, 0–5000 K: the thermal state whose
     nodes each probed mode is computed at), *Probe nodes* (3, 5 or 7; what
     each costs per mode is
     [`engines/vibration.md`](?doc=engines/vibration.md) § 4.8's), and how many orbitals
     below the HOMO and above the LUMO to save (5 each) — every item but
     *Mode selection* greyed while it is *skip*.
5. **Send to Task setup.** The line beside the button names the folder a
   Send writes into, the sidebar's, and the live check asks of it, as on the
   Structure optimization tab ([`web/tabs.md`](?doc=web/tabs.md) § 3). The Send button runs the general hand-over
   ([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 2; the
   Spectrum case, § 6, via `lib/task-handover.js` — the same route
   `/structure-optimization` uses):
   the server renders the parameter template, the structure pair and
   `task.1st.json` (carrying `calculation: "vibration"`) and writes them into
   the selected folder, every file or none, and Task setup shows the one
   stage the hand-over proposes (`freq`, the server's
   `jobset.ladder.fresh_stages`) and writes the description.
   **This tab renders no deck** — the deck is written by `prep`, on the
   machine that runs it
   ([`execution/script-preparation.md`](?doc=execution/script-preparation.md)).

When the job runs it writes a `.spectra.json`; opening the stage's folder
on the Results tab opens it and fills the chart, and a run still going is
followed there (§ 7). On SIESTA the run's result writer writes it as the
run stands ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) — so the launch is the last step a
person takes on both engines.

## 6. The routes

The viewer asks four spectra routes; the Results tab's Export bar and each
chart's Export button ask the export routes; the sweep page (another viewer)
asks the last. The full request and reply of each is
[`web/web-api.md`](?doc=web/web-api.md) § 4's row, the load's in full § 5a; the describe half's routes — the
catalogue's schema, the live checks, the hand-over — are this chapter's § 5's.

| route | asked by | takes | answers |
|---|---|---|---|
| `POST /api/spectra/load` | the viewer: opening a result, the 2-second follow (§ 7), *Update* (§ 2.1), the frame-set dialog's note (§ 4.3) | `{path}` — the `.spectra.json` the Results tab's dropdown picked, fenced inside the projects tree — and what the page asks: `temperature_k` (§ 4.1), `infrared` (§ 3.2), `raman` (§ 3.3), `relative_threshold` (§ 2.1), `frameset_state` (§ 4.3) | `{ok, results, run, phases}`: the result whole, the page's constants and every view asked, each key as [`web/web-api.md`](?doc=web/web-api.md) § 5a names it; `run`, how the run the file belongs to is doing; `phases`, where each phase stands (§ 3.1). Or a typed error with a `kind` — a missing file 404 (`not_found`); a request with no `path` (400, no `kind`); a file that is not one JSON object (`malformed`), a refused field of the file (`field`), a result older than its version floor or stating no version, or a result file in no run (`parse_error`), a refused ask (`ask`, each box named by its label, § 2.1) 400 — each refusal, the key it names and the value the page puts back (§ 7): [`web/web-api.md`](?doc=web/web-api.md) § 5a |
| `POST /api/spectra/weights` | *Write weights* (§ 3.4) | `{path, stage, weights}` — the result shown, a stage it shows a column for, the column as shown: `{"<mode>": weight or null}` | `{ok, stage, written, column}` — the file written, by its absolute path, whose folder the page announces ([`web/projects.md`](?doc=web/projects.md) § 2), and the stage's column read back, the shape of one of `raman_weights.stages`; 400, its words said: a stage the result shows no column for — one that lists no mode yet among them — a mode outside the column's modes, a weight not a number from 0 |
| `POST /api/spectra/raman-stages` | *Write the table* (§ 3.3) | `{path, raman, relative_threshold}` — the result shown, the laser and width applied (`{excitation_nm, broaden_ev?}`), the share applied | `{ok, written}` — `<label>.raman-stages.json` written, by its absolute path, whose folder the page announces ([`web/projects.md`](?doc=web/projects.md) § 2); 400, its words said: a result the table does not merge, an ask its reader refuses, a calculation that does not read |
| `POST /api/spectra/frameset` | *Write frame set…* (§ 4.3) | `{path, mode, nodes, out}` and the state's value — `temperature_k` or `quanta` as the dialog names the state, or `mean_quanta` — the result shown, whose folder the server takes as its run's; the mode's number and the frame count, one of `constants.frameset_nodes` (`vibration.OFFERED_NODES`), each as sent and refused by its door where it is no whole number; the pair to write, inside the tree, where a file may be written | `{ok, path, written, frames: [{q_sigma, max_atom_displacement_ang, weight}], lines, holds, straight_line_stretch, said}` — each frame's line, what the state holds, the bond check's line (`null` for a vibration with no bond) in the words the command line prints, the pair's address in the tree and its full path, what the writer said — or the toolkit's refusal in its words (400) |
| `GET /api/export` | the calculation's Export bar (§ 3.3; [`web/results.md`](?doc=web/results.md) § 1.1) | `?path=` the result shown, `format=` `netcdf` or `csv`, and the export's asks by name ([`model/datafiles.md`](?doc=model/datafiles.md) § 5a) | one zip, its name the server's, and what it holds without in `X-Molbuilder-Said` ([`model/datafiles.md`](?doc=model/datafiles.md) § 5a) — or `{ok: false, error}`, 400 naming what is refused, 404 for nothing there |
| `GET /api/export/offer` | the calculation's Export bar | `?path=` | what the export takes — its forms, its asks, the document that reads it — or `null` for a path in no calculation |
| `POST /api/export/chart` | each chart's *Export ▾* (§ 3.3; [`web/results.md`](?doc=web/results.md) § 1.2) | `?format=`; `{path, chart, chosen, curves, marks}` | `<label>.<chart>.nc` or its tables ([`model/datafiles.md`](?doc=model/datafiles.md) § 5b) |
| `GET /api/spectra/sweep` | the sweep page ([`web/presenters.md`](?doc=web/presenters.md) § 1, § 4; its record [`engines/vibration.md`](?doc=engines/vibration.md) § 5.9), not this viewer | `?path=` a SIESTA vibration's `<label>.fc-sweep.json` | `{ok, record}`, read through its reader, the registry's `fc-sweep-json`, each row of a stage without a result (`pending`, `failed`) with its `words`, the record's printed table's (`displacement_sweep.row_words`), and each of `stages[]` whose run is not *complete* with `its_run_words` (`job.its_run_words`), each of which the page shows; a record of any version read by key, its version said in `X-Molbuilder-Said`; one that does not read, a 400 in its reader's words with its way on |

Each follows the app's `{ok: …}` envelope, the exports' files aside. Held
atoms travel with the structure, never as a form field (§ 8).

**A load, and what each part of its answer draws:**

```mermaid
sequenceDiagram
  participant P as Person
  participant V as The spectra viewer
  participant S as POST /api/spectra/load
  P->>V: picks a .spectra.json in the Results tab
  V->>S: path, the animation's temperature, the infrared ask, the laser if applied, the share if typed
  S->>S: reads the file and its run, builds the modes once, works out each view asked
  S-->>V: ok, results, run, phases
  V->>P: the chart's lanes, by each channel's band or a view's
  V->>P: the table: each number in its words, its mark, the notes
  V->>P: the run summary, the Methods paragraph, the phase dots
  V->>P: the level diagram from each probe, the thermochemistry tab
  V->>P: the animation, at the zero-point amplitude or the thermal spread
  V->>P: the bar's line: a view not given, and why
  loop while run.live, or a weight column's stage is live
    V->>S: the same ask, every 2 seconds
    S-->>V: the file as it stands now
  end
```

The reply on the carried methanol (§ 1.1), asked nothing but its path:

```python
>>> reply = load("methanol")
>>> sorted(reply), reply["run"]["live"]
(['ok', 'phases', 'results', 'run'], False)
>>> r = reply["results"]
>>> r["relative_threshold"], r["constants"]["default_relative_threshold"], r["infrared_asked"]
(0.0001, 0.0001, True)
>>> r["bands"]
{'ir': {'found': 'no gap', 'holds_a_band': True}, 'raman': {'found': 'no gap', 'holds_a_band': True}}
>>> m = r["modes"][0]
>>> round(m["frequency_cm1"], 6), m["ir_intensity_km_mol_words"], m["ir_active"], m["raman_activity_a4_amu_words"], m["raman_active"], m["activity_class"]
(338.087056, '124', True, '3.68', True, 'both')
```

The carried run reads as it ended, *finished*
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1), so
its `run` is not live and the viewer does not follow it. Both channels hold a band — their strongest
strength above the band floor
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6) — with no gap of
two decades among the strengths, and every mode is active in both at the
default share — mode 1, the torsion, the strongest in the infrared.

## 7. Live updating, and what a reload does

The file is the one picked in the Results tab's dropdown — the only route; a
second way to name a file would be a second answer to which file is shown
*(the user, 2026-09-28)*. It is read in its run, by the one door every
reader of a result by its file asks
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1): any result file but one at its
run's root (`vibration_frames.result_in_its_run`) is refused by name, its
way on said (`parse_error`). If you pick a spectrum whose calculation
is still running, the viewer **follows it by itself — it polls
`/api/spectra/load` every 2 seconds** and redraws as new modes arrive — weights
typed and not written kept over each redraw, and the follow going on while any
weight column's stage's newest run is live (§ 3.4) — and the
status line above the phase dots says it is following, the run's own
detail beside it — a run of points' count ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
§ 1.4). (That's a faster
cadence than the trajectory viewer's 15 seconds — a spectrum job produces its
phases in quicker bursts.) The poll stops when the run is no longer live, nor
any weight column's stage's newest run (§ 3.4) — finished, failed or never
launched, the state the server sends with the file
(`run`, read by the one run-status reader, [`web/results.md`](?doc=web/results.md)
§ 4.1) — when the file
goes away or keeps failing to load, and with the viewer — another pick, or
leaving the tab. Each answer serves where each phase stands (`phases`, from
the result and its run's state, by the one door of
[`engines/vibration.md`](?doc=engines/vibration.md) § 4.9), and the page
draws it: the phase dots, the status line's phase underway (§ 3.1); a run
that stopped says so on the status line, in the run's own words.
A phase flag never stops the poll: a run killed mid-phase states no
completion, and only the run's state says it has ended.

**How far a run is, and each call's state, come from its index**
([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 7), and no walk
through the calls' folders is made to show them. **What a load does read, it reads once** *(the person, 2026-12-31, of a load on
Sol that took more than 45 seconds; [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
§ 6, each run's points read once per answer)*. A load — and each poll, the
same ask — reads the shown run once: its one reading
(`runstatus.run_reading`, from `continuation.points_shown`), its result and its Raman view. What it serves
beside them takes those, never reads them again: the load asks each
stage's newest result once (`displacement_sweep.stage_results`), and the
table across the stages (`raman_stages`, § 3.3) and the weights of the
calls (§ 3.4, `raman_stages.weights_of`) both take that one answer. Which
run each reads, and where the load's handed reading is used, is
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.2, notes 2 and 4, and § 5, note 2: the
stage's result its newest run ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2,
`latest_attempt`), a stage's calls its newest launched run
(`stage_rows`), the handed reading where the two are one run. No stage's
run is walked twice in one answer.

**Coming back to the tab asks the file on screen once more**, as a poll asks
it, live run or not — so a phase written while you were away is drawn, and the
mode, the animation's camera and the level diagram's zoom you left stay as
they were, and an ask that fails says so on the status line in the server's
words, the drawing kept; coming back is the page turning visible, the one event the viewer listens to, as the Results tab's
picker does ([`web/results.md`](?doc=web/results.md) § 2.1, *Come back to the
browser tab*).

Like every Results-tab viewer, the spectra viewer is a small **state machine**
(idle → loading → loaded / watching → error), and **Reload opens the same file
afresh** — the same reset a file-switch does. The full "which state
resets what" rules live in [`web/results.md`](?doc=web/results.md) § 4. One thing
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
restored only where its control can hold it — a choice among its select's
options — so a pairing the page has no name for never becomes a blank one;
what a value means is the server's to say (§ 2.1): **a remembered choice the
server refuses** — the load refused for a value it asks (`kind` `ask`), the
server naming which value (`ask`, § 6) — goes back to its default alone
*(the user, 2026-12-02: "Only the refused one")*: the animation's
temperature, the share, the laser, the width, the light's direction (its
select and, for a vector, its three numbers) or the partition — a width
refused never takes the laser with it, nor a partition the direction —
every other choice the person kept stays, the refusal is said on the bar's
line in the server's words, which name the box or the choice, *a
remembered choice was refused: … — it is back at its default*, and the
file is asked again, so a stored value never turns every load into a
refusal. Two refused in turn — the second at the load asked with the first
put back — are each named on the line, in order. **A file the server
refuses** — a field its reader will not take
(`kind` `field`), whatever is asked beside it — keeps every remembered
choice: the refusal is said on the status line, and nothing is asked
again.

**They are kept where everything else is kept** — the workspace
([`web/workspace.md`](?doc=web/workspace.md)), as the draft of the tag
`results:spectra:ui`. That is the same lane MolView uses
for a viewer's camera, frame and switches
([`web/molview.md`](?doc=web/molview.md) § 11.2b, "looking is not changing"), and
it matters that it is not a second store of its own: [`web/workspace.md`](?doc=web/workspace.md) § 4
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

## 8. Held atoms travel with the structure

Held atoms are a fact of the **structure**, never a form field — a form
default would be a second copy of a structure fact, editable into
disagreement with the structure it describes:

- **Where they are set.** They are the atoms labelled `frozen_atoms` or
  `frozen_for_spectrum` on the **Molbuilder** tab, saved with the structure;
  a vibration holds both. They ride the structure's own files — the
  `.molstruct.json` half of the pair the hand-over writes. This tab's inspect
  card is read-only and changes no label
  ([`web/molview.md`](?doc=web/molview.md) § 9.4).
- **What reaches the calculation.** The Send exports the model **in one
  read** (`exportFile()`), so what is drawn held is what the calculation
  holds. This page calls them *Frozen atoms* in its help text, and the run
  summary counts them as *Free / frozen*, beside each held label's share
  (`results.held_said`).
- **What the result says of them.** What the harmonic analysis took out, and
  over which atoms the Hessian ran, is said beside the result
  (`removed_motions`, [`engines/vibration.md`](?doc=engines/vibration.md)
  § 4.5), not only in the file. The result's reader refuses
  a file whose free and held lists overlap or leave an atom out
  ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.7), so the viewer
  never meets one when it draws a displacement.

What holding means, held through every phase, what the run says of it and
the labels' common road: [`engines/vibration.md`](?doc=engines/vibration.md)
§ 1.2, § 2.3, § 2.3a. How many vibrations it leaves — not $3N-6$; the carried
CO₂'s $6 - 2 = 4$: [`science/normal-modes.md`](?doc=science/normal-modes.md)
§ 3.1. The rule for every engine:
[`engines/overview.md`](?doc=engines/overview.md) § 3.

**The relaxation record travels the same way**. A pair exported
from the Results tab of a finished relaxation carries `info.relaxation` beside
`info.calculation` ([`model/parse.md`](?doc=model/parse.md) § 5b.1); the tab
reads nothing of it itself — the gate does, and its findings land on the
`already_relaxed` card like every other finding about that field, so the
record is displayed where the choice is made
([`engines/vibration.md`](?doc=engines/vibration.md) § 2.2, the record table).
The Metadata pane of the viewer shows the raw store.

## 9. The module's files

| file | role | loaded as |
|---|---|---|
| `static/spectra/viewer.js` | the Spectrum tab's page script | an ES module (it imports the structure card, `lib/structure-card.js`, which mounts MolView) |
| `lib/spectra/core.js` | the shared module: the form, the chart's lanes, the table, the bar, the level diagram, the animation's inputs, the routes it asks | a classic script, registered as `window.molbuilder.spectraInspector` |
| `lib/inspectors/spectra.js` | the Results tab's spectra viewer | an ES module (it imports VibrationView's `mount`) that registers through the global `molbuilder.inspectors.register` |

So the module loads as a plain script and the viewer registers through
`window.molbuilder`, the runtime registry sequencing them. Which front-end
modules are ES modules, and what converting the rest asks, is
[`web/overview.md`](?doc=web/overview.md) § 6; [`web/presenters.md`](?doc=web/presenters.md)
is the viewers' registry.

## 9a. Which modes get the expensive treatment, and what the paper says

**Two things the deck decides that nothing else can, and both end up in what
you publish.**

### 9a.1 Which modes get the extra calculations

Two results are computed mode by mode, each with its own choice of modes and
one meaning per setting — each setting's meaning, default and refusals are
[`engines/vibration.md`](?doc=engines/vibration.md) § 3.1:

- **Raman, on SIESTA: *Raman for*** — shared by both engines, under *Raman*
  (§ 5, step 3), live while *Compute Raman* is on: *All modes* (the default)
  or *Modes in a frequency range*, *Raman from* – *Raman up to*. Every mode's
  two optical calls are planned and those it picks are on; the stage's
  weights turn a mode on or off before the run or while it goes, set on the
  modes table (§ 3.4;
  [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3). On
  PySCF, whose Raman is every mode at once, it narrows nothing and the
  settings gate says so.
- **The orbital probe, on PySCF: *Mode selection*** — on PySCF's own form,
  under *Orbital energies along a mode* (§ 5, step 4): `skip` (*No mode: the
  probe is off*, the default), `all` (*Every mode (within the window)*, within
  *Probe modes from / up to*), or `explicit` (*Modes listed by number*), mode
  numbers from an earlier run; the form greys the window outside `all` and the
  list outside `explicit`. Which modes a run probes, what each costs, and why no selector
  ranks modes by Raman activity:
  [`engines/vibration.md`](?doc=engines/vibration.md) § 4.8.

### 9a.2 The Methods paragraph

The page shows the Methods paragraph the result carries — what will be
done, composed before the run (PySCF and SIESTA each by their own
composer) — with what only the result settles added at load: which
infrared route ran, and the sentence of each infrared or Raman view shown
(§ 3.2, § 3.3). Who composes each part, and what each sentence says, is
[`engines/vibration.md`](?doc=engines/vibration.md) § 4.10.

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
tab reads that file and draws it; what is derived at load — the views — is
computed on the server and served beside the file's own fields, each
mode's marks and class served as shown (§ 2), as § 6's load row and
[`web/web-api.md`](?doc=web/web-api.md) § 5a say.

### 9b.3 A second engine, and what the file says when a number is missing *(user, 2026-09-23)*

The calculation has **two engines**
([`engines/vibration.md`](?doc=engines/vibration.md) § 1.3): PySCF for isolated
molecules, SIESTA for slabs and junctions — where the point is consistency,
the same pseudopotentials, orbitals and functional as the transport the modes
will be displaced for. SIESTA yields **frequencies, mode shapes and, with *Compute IR* on, every
atom's charge at every force-constant step** — the free atoms' infrared derived from
them (§ 3.2) — and, where its optical calls ran, the Raman at a laser the
person names (§ 3.3; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md)
§ 2). So the file has to carry a result with pieces missing, and say so.

**One file, every engine; a missing number is ABSENT, never zero.** `engine`
names who produced the file. A key an engine cannot produce is absent or
`null`, and a reader treats that as *not computed* — a different statement
from `0.0`, which is a measured absence (`ModeData`'s own rule, and the
`partial` activity class). The consequences, for an engine that cannot
compute a channel and for a run that did not ask for one:

| where | what a reader sees |
|---|---|
| the chart | **mode positions, not a spectrum**, when no mode carries a strength (§ 2, *Why there are no heights*) *(user, 2026-09-28)*. With some strengths computed — a SIESTA result's infrared of the free atoms among them — a lane whose channel is missing says *not computed* across its panel, its axis naming the quantity alone — SIESTA's Raman, before a laser is applied, the words of § 3.3 ([`web/spectrumchart.md`](?doc=web/spectrumchart.md) § 6.2) |
| the rug | part of the chart: every mode, its class from the marks shown (§ 2), in the `partial` colour where a channel's mark is none — not computed, or no laser applied yet for SIESTA's Raman — never `silent`, because nobody looked |
| the modes table | **a column the file's route cannot compute is not shown** — columns follow what the run asked and its route computes (§ 3); the per-mode orbital columns on SIESTA read BY ROLE: the file's own config carries no switch for them. Within a route, a `—` in a cell, not a `0.00`; the CSV export follows the table |
| the electronic-structure tab | on SIESTA, the page's sentence: *This route computes the modes, not the electrons' response along them. That response is the projected density of states at structures displaced along a mode -- planned, not built yet.* — molbuilder does not compute it; the sentence never names the probe's *Mode selection*, which a SIESTA vibration does not have. On PySCF: *not requested* under `skip`, *not in the selection* for a mode the selector left out — the selection in the file from the first probed mode on, whole once the probe's phase is held — and for any other mode *the check has not reached this mode*, *yet* only while its phase is underway or still to come, as the load serves it (`phases`, § 3.1) |
| the run summary: a channel the route lacks | *not computed on this route* — the per-mode orbital energies on SIESTA — by the same rule |
| the run summary: the relaxation | its phase as the dots say it (§ 3.1), then, where the result carries its `relax` call's record (SIESTA, `relaxation.record`), the record's own words — the run it ran in named, so a relaxation taken over from another run names that run: *complete — Relaxed on SIESTA in 01_freq/run-0/relax to 0.0100 eV/Å in 12 geometry step(s).* ([`model/parse.md`](?doc=model/parse.md) § 5b.1; [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4) — else its steps; then the force judged at the measured geometry, and a warning only where due |
| the run summary: a channel not asked | *not requested* — the load route's one reading for the infrared (`infrared_asked`), its phase for the rest, on either engine: a run with *Compute IR* or *Compute Raman* off among them |
| the run summary: how each strength was obtained | its route in the words the load route serves (`ir_route_words`, `raman_route_words`), composed in the route wording's one home beside the Methods paragraph's route sentences (`spectra.methods`): PySCF's infrared *computed — analytic ∂μ/∂R (no extra SCFs)* or *computed — finite-difference dipoles*, its Raman *computed — finite-difference polarizabilities (±0.005 Å)* — the step the result states; SIESTA's, the two rows below; a sweep its run still runs, the phase underway (§ 3.1). The page compares no route word: whether the Raman is SIESTA's optical calls' and whether a Raman asked computed none are the load route's answers (`raman_optical`, `raman_none_computed`, `spectra.raman`), as the infrared's are (`infrared_asked`, `infrared_source`) |
| the run summary: SIESTA's Raman | where its optical calls ran, the route and the step its calls were pushed by (`raman_step_words`), then the view at the laser and its cut, *not given:* and the server's reason, or the laser asked for (§ 3.3); where Raman was asked over a range that kept no mode, *none computed — the Methods paragraph says why* |
| the run summary: SIESTA's infrared | where the result states its charges, *from the run's charges* and the view (*the free atoms (2), along z, Hirshfeld*), or *not given:* and the server's reason; where a result asked for one carries none, *none in this result*, the reason itself said once, in the bar's place (§ 3.2) |
| the thermochemistry tab | labelled by its regime (§ 3.1, *A third, run-level tab: Thermochemistry*): on SIESTA the vibrational contributions alone, with what they are good for and where they stop ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.7) |
| the write-up | names what was computed — on SIESTA the charges recorded and the Raman route, its optical calls or none requested; at load the infrared and Raman views shown, their citations among the result's keys (§ 3.2, § 3.3); the file and the viewer name what was not, so an absence cannot be read as a zero |

**What the file carries for each engine** — the molecular-orbital block
optional as a whole, the strengths `null` on every SIESTA mode, the routes
recorded per run, the SIESTA metadata naming the `.FC` file and its range —
is [`engines/vibration.md`](?doc=engines/vibration.md) § 6.5. The tab draws a
`null` equilibrium energy as a dash, never `0.00000000`, says the Raman line by
route rather than by a phase flag, and reads `phase_ir` in the change
fingerprint.

## 10. Test map

The calculation's own tests — the rank rule, the decks, the result's checks,
the end-to-end runs on both engines — are mapped in
[`engines/vibration.md`](?doc=engines/vibration.md) § 10; the readout's and
the frame set's rules are the toolkit's rows, `tests/test_vibration_frames.py`
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 8).
This tab's, by what each shows:

**The Raman across a calculation's stages** (§ 3.3) —
`tests/test_refine_raman_e2e.py::test_the_spectra_page_serves_the_table_beside_the_result`:
on a real CO₂ with a *Refine Raman* stage, the load door serves the table
beside the first stage's view, each mode's row in the view's shape with its
stage, each mode's Raman mark the table's and the Methods paragraph stating
the table's cut; the stages not shown yet in the sweep's words, on the
carried CO₂ with a refinement not prepared
(`tests/test_refine_raman.py`). The two columns and
the shading drawn in a browser are untested; the page's load is checked.
*Write the table* by clicks, at the laser, width and share applied, the file
the load's table at the same ask
(`tests/test_refine_raman_e2e.py::test_write_the_table_writes_the_table_as_shown`);
a script's write read back and written again at another laser
(`tests/test_refine_raman.py::test_a_script_writes_the_table_and_reads_it_back`);
`summarize task`'s next step asking for the laser in words, the line run as
printed and then with `--excitation-nm`
(`tests/test_refine_raman_e2e.py::test_summarize_writes_the_table_at_the_laser_the_next_step_asks_for`).

**Each stage's weights** (§ 3.4) — on a real CO₂ with a refinement prepared,
the refinement's column set by clicks: a weight typed, *Write weights*
cancelled and the file unchanged, then confirmed and the column as shown
written and drawn as read back, the table sorted by a stage's weight
(`tests/test_refine_raman_e2e.py::test_setting_a_refinements_weights_on_the_results_tab_writes_the_column_as_shown`);
the route creating the file on a stage's first write and rewriting it after
(`tests/test_raman_order.py`); the first stage's finished result followed
while its refinement runs, and a stage that lists no mode yet saying why
with no cell to type in (`tests/test_refine_raman.py`); an older run's
result showing its stage's newest run
(`tests/test_siesta_vibration_e2e.py`); a run with every call left out
served its column (`tests/test_spectra_no_spectrum_sentence_e2e.py`); the
weights typed and written dropped on a file switch
(`tests/test_spectra_transition_js.py`); a weight being typed keeping
the keys and its cursor when the table is drawn again
(`tests/test_refine_raman_e2e.py::test_a_weight_being_typed_keeps_the_keys_when_the_table_is_drawn_again`),
the one list keeping them on a control inside a row by its id
(`tests/test_one_stop_list_js.py`).

**The run summary's held atoms** — `tests/test_the_run_summary_names_each_held_label_e2e.py`:
the carried CO₂'s *Free / frozen 2 / 1 (1 frozen_atoms)*; and
`tests/spectra/test_blueprint.py::test_the_line_under_the_mode_box_is_served`:
the load serves each held label's share (`held_said`), the spectrum's own
label too ([`engines/vibration.md`](?doc=engines/vibration.md) § 2.3a).

**The layout and the views** (`tests/test_spectrum_results_e2e.py` unless
named):

- `::test_the_animation_stays_in_view_beside_the_views` — § 3: the
  animation beside the table and in view while the page scrolls, and
  between the chart and the tabs on a narrow card;
- `::test_each_vibration_chart_exports_what_it_draws` — § 3.1: the levels at
  the probe's nodes along $Q$, the panel's numbers and the table's gap
  shift the load route's, a marked level named so;
- `::test_the_load_door_serves_each_probed_modes_view` — § 3.1;
- `::test_a_channel_the_run_never_asked_has_no_band_answer` — § 3.3: the
  load route's band answers on a PySCF water run with Raman off — a channel
  no mode states answers none, so its lane says *not computed*;
- `::test_the_line_under_the_box_follows_the_size` — § 4.2;
- `tests/spectra/test_spectrumchart_handle.py::test_a_lane_whose_values_hold_no_band_draws_none_and_says_why`
  — the lane's words where the server's rule finds no band;
- `test_vibrationview_maths_js.py` — the animation's eigenvector math.

**The marks and the share:**

- `tests/spectra/test_blueprint.py::test_the_load_door_serves_the_classes_at_the_share_asked`
  — § 2.1: the carried methanol's verdicts in both channels and its classes
  at a hundredth, the share said back, the file untouched, a share not
  between 0 and 1 a 400 of the ask's kind, its box named by its label;
- `tests/spectra/test_blueprint.py::test_a_refused_ask_is_its_own_kind_and_names_its_box`
  — § 2.1, § 4.1, § 6: the temperature, the laser, the width, the share,
  the light's direction and the partition refused, each a 400 `kind` `ask`
  naming the value refused (`ask`), each box named by its label on the
  page as served, a direction past every float refused, never a crash;
- `test_spectra_transition_js.py::test_a_refused_value_alone_goes_back_to_its_default`
  — § 7: on the route's own answers, a remembered width refused goes back
  to its default and the laser stays, a partition and the direction stays,
  a temperature and then a share refused in turn each named on the bar's
  line, the file asked again;
  `::test_a_temperature_typed_while_a_load_is_on_its_way_is_asked_when_it_lands`
  — § 4.1: -5 typed while the load is held off the wire writes nothing,
  is asked once the load's answer is drawn, and is refused under the box,
  the temperature kept; 500 typed while a load refused for a remembered
  share is on its way waits in its box through the share's put-back, and is
  asked once the load asked again lands (§ 4.1, § 7);
  `::test_a_vector_applied_reads_as_typed_after_a_reload` — § 2.1,
  § 7: the vector's boxes as typed, the bar not *changed* after a reload;
  `::test_a_file_the_server_cannot_find_is_said_in_its_words` — § 7: a
  file gone from the carried methanol's folder said on the status line in
  the route's own words ([`web/ui-contract.md`](?doc=web/ui-contract.md)
  § 12.1);
- `::test_each_infrared_cell_carries_its_mark_at_the_share` — § 3: the
  probed PySCF water's IR cells in the server's words with their marks at a
  tenth, the CSV's numbers as served and its `ir_active_relative_threshold_0.1`;
- `::test_remembered_settings_show_in_their_controls` — § 7: the speed and
  size moved, the page reloaded, their readouts; § 2.1, § 3: the share's
  box greyed at the default, a share the server refuses said on the bar's
  line in its words, a share typed and the water's Raman cells each
  its number in the server's words and its mark, the CSV's mark column,
  the box and the marks kept through the reload, the box cleared greyed at
  the default again; the probe's columns and the CSV's `has_es` not shown
  on a run that asked no probe;
- `tests/spectra/test_blueprint.py::test_each_modes_class_follows_the_marks_shown`
  — § 2, § 2.1: the carried CO₂'s classes the marks shown make, before a
  laser and at one;
- `tests/spectra/test_blueprint.py::test_a_light_direction_and_a_partition_are_named_one_way`
  and `::test_the_bar_offers_the_infrared_views_own_choices` — § 3.2: the
  direction's and the partition's words served, and the bar's choices and
  defaults the view's own;
- `tests/spectra/test_blueprint.py::test_the_line_under_the_mode_box_is_served`
  — § 4.2: the carried methanol's C–O stretch, its move, its neighbour and
  its shares as served, no bonds served; the held atoms as the reader read
  them, the carried CO₂'s carbon; `::test_the_mode_boxs_neighbour_is_found_across_a_repeating_box`
  — § 4.2: the neighbour across a periodic or transport axis by its nearest
  image, none across an isolated one;
- `tests/spectra/test_blueprint.py::test_a_scripts_direction_is_read_by_the_number_rule`
  — § 3.2: a script's direction that is no three numbers refused in the
  view's words;
- `tests/spectra/test_blueprint.py::test_the_run_summarys_route_words_are_served`
  — § 9b.3: the carried methanol's and CO₂'s route words in the run
  summary's wording, and the Raman's two answers the page's switches read;
- `tests/test_spectra_run_summary_js.py` — § 3.2, § 3.3, § 9b.3: the run
  summary's infrared and Raman lines as the page's own readers compose them
  from the load route's answers for the carried methanol and CO₂;
- `tests/spectra/test_blueprint.py::test_a_frame_sets_mode_or_count_that_is_no_whole_number_is_refused`
  — § 4.3, § 6: 1.7, a truth value and 3.0 refused by the doors;
  `::test_the_frame_set_dialogs_refused_state_names_its_box_by_its_label`
  — § 4.3: the dialog's temperature below zero and its quanta of 2.5
  refused at the load route (a 400 `kind` `ask`, `ask` `frameset_state`)
  and the write route alike, each box named by the label the load serves
  the dialog, nothing written;
- `tests/spectra/test_blueprint.py::test_the_sweep_page_is_served_each_rows_words_as_the_record_prints_them`
  — § 6: the sweep route serves a stage without a result with the words
  the record's printed table gives it, on the carried CO₂ with a second
  stage described and the sweep summarized.

**A SIESTA result** (each test makes its own run — of the test suite's
CO₂ in `test_siesta_vibration_e2e.py`, of the carried CO₂ made again in
`test_siesta_raman_step_e2e.py`; [`engines/vibration.md`](?doc=engines/vibration.md)
§ 0 names each):

- `tests/test_siesta_vibration_e2e.py::test_the_results_tab_shows_a_siesta_vibrations_free_atoms_infrared`
  — a spectrum of the free atoms' infrared, the columns and dots by route,
  the bar's infrared choices, the columns, notes and summary of a result
  stating its charges — the free atoms' infrared shown on open, a change applied by
  *Update* under the fence (§ 2.1, § 3.2), the vibrational-only
  thermochemistry and its bars;
- `tests/test_siesta_vibration_e2e.py::test_the_page_asks_the_raman_at_a_laser_and_exports_it`
  — a result with optical calls: no number before a laser, the laser
  applied, the columns, each number in the words the server sends, the
  verdict cells, the note's step and cut, the summary and the Export
  (§ 3.3); the IR cells in the server's words with their marks, the share's
  box greyed at the default, then at 0.01 and *Update*, the antisymmetric
  stretch's Raman cell and the symmetric stretch's IR cell *inactive*, the
  CSV's mark columns naming the share and the Export carrying it (§ 2.1,
  § 3);
- `::test_the_zero_point_runs_page_names_its_step_in_one_wording` — § 3.3:
  the summary's step before a laser and after, and the ‡ note's, on a run
  under the zero-point step;
- `tests/test_siesta_raman_step_e2e.py::test_the_page_shows_each_inactive_modes_number_and_its_verdict`
  — § 3.3, on the 500 Ry CO₂ under the force-constant displacement, the
  carried calculation's other step: its three inactive modes,
  each cell its served number and *inactive*, the band its number alone,
  and the table's CSV each number unrounded, the verdict and the push as
  served.

**A run followed, and the page's state:**

- `test_spectra_transition_js.py` — the viewer's state on each transition,
  the animation temperature's pause and ask put away with the panel and an
  answer laid starting the poll's failure count again ([`web/results.md`](?doc=web/results.md) § 4.2);
- `test_the_viewers_follow_a_real_run_e2e.py` — the follow, a poll, an
  answer under its own file's name; and the phase indicator — each of the
  partial's own dots, the relaxation's included — with the sentence under
  the mode positions, the infrared line and the status line's *Run
  complete*, drawn by the page from the load's `phases` on every answer a
  run followed as it went gave (the held water, its infrared asked) and on
  each shared PySCF vibration's result at its end, against § 4.9's rule
  read from the result and its run — the phase underway only while its run
  runs;
  `::test_a_followed_runs_news_keeps_the_box_and_the_zoom` — § 3.1, § 4:
  the probed water's run followed as it goes, the turned molecule and the
  level diagram's zoom kept through its news;
- `test_coming_back_to_the_tab_e2e.py::test_coming_back_keeps_the_spectrums_view`
  — § 7: the mode and the turned molecule kept;
- `test_inspector_registry_e2e.py::test_a_spectrum_put_away_while_its_mode_box_is_built_leaves_nothing`
  — § 4's mode box still being built when the panel goes, released as it
  arrives: the box's stylesheet request held at the browser while another
  file is picked from the Results menu, then let go, so the box arrives
  after its panel has gone;
- `test_spectra_no_spectrum_sentence_e2e.py` — § 2's sentence on real
  results: a SIESTA result that asked for no infrared and one whose range
  kept no mode, a PySCF result with infrared off; the heading over each,
  *Mode positions*, and *Spectrum* over the held water's finished
  infrared.

**Describing, and a mode's frame set:**

- `test_task_setup_tab.py` — the send flow: the shared hand-over, the kind,
  and the browser-vs-command-line byte-compat pin;
- `tests/data/the_deck.toml` — the deck runs the science gate;
- `tests/test_vibration_e2e.py` — the live water runs;
- `tests/test_spectrum_results_e2e.py::test_what_a_frame_sets_state_means_is_served_as_the_script_says_it` —
  § 4.3: the load route's readout at each state, the script's own numbers;
- `::test_write_frame_set_asks_the_state_and_writes_it` — § 4.3: each
  state's fields, the note in its words, a refused number of quanta naming
  its box by the label the dialog shows, the dialog's top and *Next* still
  as the note changes, many quanta asked to confirm, the set written that
  state's.

**Not seen by a test**: a mode the animation refuses (§ 4) — no run writes
one, the result's reader refusing a file whose rows do not fit its atoms
(§ 8); the sentence for an infrared asked of charges that could not be
given — no run writes it; a file the server refuses (`kind` `field`)
keeping every remembered choice (§ 7) — no run writes a result its reader
refuses. **Not pinned**: what a restored value drives
besides its readout (the chart's width, the table's filter and order), and
a load's refit and its level diagram opened whole; the filter finding a
mode by its state (§ 3.3) — a mode with a side not done is a SIESTA
run's part-way through its optical calls; the server's sentences in the
page's own places drawn as the server's ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 12.1) — the
renderer's rule is `tests/test_server_words_js.py`'s; the page's places can
be asked on its DOM under node (`run_node`'s `dom`, [`process/testing.md`](?doc=process/testing.md)
§ 4), as `tests/test_frameset_card_js.py` asks the frame-set card's, and
have not been yet.
