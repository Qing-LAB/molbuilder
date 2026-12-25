# Transport results — the record, the report and the data file

**Role:** contract
**Domain:** engines → transport
**Companions:** [`engines/transport.md`](?doc=engines/transport.md) (the calculation: its stages, its
parameters, § 2a.10 the bias treatment, § 2a.11 the directory structure and
a run's points); [`model/datafiles.md`](?doc=model/datafiles.md) § 7, § 9.1
(the data file's every group, variable and attribute, by name);
[`web/results.md`](?doc=web/results.md) § 2.4, § 2.5 (the Results tab's
ladder and the report's page: its layout, its two selections, each part's
door); [`model/parse.md`](?doc=model/parse.md) § 5d (each stage's run
record); [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) (the same results read in Python); [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md)
(a run copied in from a finished calculation).

Part of the transport family; start at [`engines/transport.md`](?doc=engines/transport.md) § 0.

**What this contract owns.** What a transport calculation's results are and
how each is read: a device run's row while it runs (§ 1); the atoms in the
user order (§ 2); the record and the report composed from it — the curve and
its treatment, the Fermi levels each in its own frame, the provenance chain,
the ladder's state and a transmission's loop (§ 3); a point's digest, the DOS
by region (§ 4); the frame dimension (§ 5); the data file
`<label>.transport.nc` (§ 6) and its export (§ 7); each stage's report and the
device's charges (§ 8); the device's charge, its reference energy and
`TS.dQ` (§ 9); the current's direction (§ 10); and how the report is composed
on read (§ 11). Every name the data file holds is said in
[`model/datafiles.md`](?doc=model/datafiles.md) § 9.1; the page that draws
the report is [`web/results.md`](?doc=web/results.md) § 2.5.

---

## 1. While a device runs — its row says where it is

**A device run's row says where it is** while it runs
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2;
[`model/parse.md`](?doc=model/parse.md) § 2b, `doing`): until its first SCF row, which lead's
surface Green's function TranSIESTA is computing and the file's estimated
size — the stretch Sol's device job 66108241 spent its hours in on
2026-10-19, its row saying only *running* — or, a later frame's point at the
same voltage, that the leads' functions are reused ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11); then the rows
speak: a first point's periodic SCF (*periodic SCF iteration 3*), the charge
distribution at the switch where a point starting from a `.TSDE` goes at
once, then *NEGF SCF iteration N*. The monitor's status line says the same
words, from the same reading (`parse/engines/transiesta.py`).

## 2. The atoms, in the user order

**In the user order** ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.2,
I1 and I8): the report draws the composed junction put back in the user order — its load
asks the load route to restore it — while `junction.xyz` stays the engine's
record, since the device's regions and the leads are read from it in its
order; a projected-DOS selection is named in the user order, mapped into the
junction's through its order record and its `atoms` and `outside_device` back
(`Structure.map_from_user_index`, `Structure.map_to_user_index`). The data file's atom
axis is in the user order, the composed junction restored, and the record holds
no atom's row — its DOS is per region.

## 3. The record and the report — what it holds, the curve, the Fermi levels, the provenance, the ladder

The deliverable of a transport calculation is the **transmission** stage's
output. Everything else in the tree exists to make it trustworthy, and the
surface should present both.

**What the record holds.** `summarize task` composes it from the stages'
records and writes it as `<label>.transport.json`; the Results tab composes
the same record on read (`/api/transport/record`):

- each stage's state and detail — the one status door's, as `jobset status`
  and the ladder say it — with a stage's SCF as it ran (every row of its last
  step, phase-tagged, with the criteria each phase had to reach); the seed's
  and the device's energy and SCF convergence; the device's NEGF phase's own
  E_F, charge and cycles; each lead's E_F;
- per bias point and spin channel, T(E); T(E_F), the conductance and the
  current — the junction's total, and as TBtrans printed it (§ 10); the device
  DOS, the leads' spectral and bulk DOS and the transmission eigenchannels
  TBtrans was asked for — its k-averaged text files, on the data file's
  energies — and the DOS by region from each point's digest (§ 4;
  [`model/parse.md`](?doc=model/parse.md) § 5e);
- the points without a transmission, as `pending` (said *not ended*),
  `not_run` (said *not run*: its ended walk never started it) or `failed`, in
  their run's words;
- for a frame set, each point's frame and that frame's `customized` rows, the
  I–V per frame, the frames' average at each voltage (§ 5) and the frame set
  it is taken over, cited — the pair and its files' sha256, its rows with
  their meanings (`frame_set`,
  [`engines/transport.md`](?doc=engines/transport.md) § 2a.9);
- the I–V with its treatment named, the provenance slot and its chain, and
  the caveat — each below.

The PDOS of atoms you choose, by orbital type, is no part of the record: it
is asked of `/api/transport/pdos` when wanted (§ 6, *A PDOS of the atoms you
choose*). Beside the JSON, `<label>.transport.nc` holds the same composition
as data on its grid (§ 6).

**Asserted, not checked**: T(E)'s energies are relative to E_F by TBtrans's
convention, and the record says so (`energies_relative_to_ef: true`);
nothing measures it against the output, and nothing is asked to. The
`.TBT.nc` reader was checked on a real run's file — the carbon-chain walk,
2026-10-07 ([`web/results.md`](?doc=web/results.md) § 2.5).

**The caveat, on every record** (`record.CAVEAT`): a DFT-NEGF conductance
with a plain GGA functional places the molecule's levels too close to E_F,
and so overestimates a molecular junction's conductance, often by one to two
orders of magnitude — T(E) is read for where the levels are and how they
couple, not for an absolute conductance (how far, and what closes the gap:
[`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 1).

**The curve, and what it is.** T(E) for a single-bias calculation, or the family
T(E, V) for a sweep — shown **with its treatment named** ([`engines/transport.md`](?doc=engines/transport.md) § 2a.10). An I–V
obtained by integrating the single zero-bias slice is labelled *low-bias
approximation: yes*, beside the curve **and beside the I–V table** (the rule,
and why: [`engines/transport.md`](?doc=engines/transport.md) § 2a.10, *The
labelling rule*). Under the low-bias approximation the I–V table is the
record's own (`record.low_bias_iv`): one current per listed voltage, signed
as the voltage is, computed from T(E, 0) with the
Fermi tails at the deck's electronic temperature, and a voltage the energies
the run wrote do not reach is a blank with the reach it would need. A sweep's point not done is a gap in
the family and in the I–V, said as not done — never filled in ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11).

**The Fermi levels, each in its run's own frame.** The seed's and the leads'
E_F are in their periodic cells, where the cell-average potential is zero;
TranSIESTA fixes the Hartree potential on the boundary plane instead and
reports the device's E_F in that frame — on a 52-atom test junction (Au(100)
leads bridged by S–C≡C–S, run 2026-10-08) 5.17 eV beside the leads'
−1.92 eV, a convention and not a mismatch. The record says so in one
sentence (`record.fermi_frames`: the device's E_F; the `ts-Vha` TranSIESTA
printed in its **periodic start** — the device cell's SCF before the NEGF
cycles, which sets the shift between the two zeros; the device's E_F back in
the seed's frame; and its difference from the seed's own, a number and no
verdict), printed by `summarize` and shown under the stages table, so no reader
compares the two numbers raw. The NEGF cycles print a `ts-Vha` too, and it is
not this shift (on the e2e chain it would put the two levels 31 meV apart; the
periodic start's puts them 1 µeV apart). **A run continued from a density file
has no periodic start** — TranSIESTA carries the E_F over in that file (a
0.2 V point that read the 0 V point's `.TSDE` kept E_F −6.151179 eV) — so its
shift is the one printed where the chain of runs began, and the sentence names
that run; when that run is no longer in the folder, the device's E_F is given
alone, in TranSIESTA's frame, saying why *(the user, 2026-10-25)*. None of this
enters T(E), G or the I–V: it places two numbers side by side. The lead
Hamiltonians are aligned to $\mu = E_F \pm eV/2$ inside TranSIESTA; T(E)'s energies
are measured from the device's E_F, which TBtrans subtracts (`m_tbt_hs.F90:417`) —
under bias the leads sit at $\pm eV/2$ from it.

**The device, side-on.** The transport axis is c = z; looked at down z a
junction is a square with the molecule hidden inside it, so the report's Device
view looks along x (the viewer's `lookAlong`), the leads at the two ends.

**The provenance chain.** Which device run, which lead runs, which relaxation
the junction came from. A transmission curve without its chain cannot be
interpreted, reproduced, or compared with another.

**The ladder's state.** Which stages are prepared, running, concluded or failed
— because a transmission that has not run yet is *pending*, never a failure of
the calculation, and a reader needs to see which of five stages is the one still
outstanding — and, on a stage that sweeps the bias, which of its points are
done, read from each point's own files ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11). **A transmission says how
far its loop is**: each point not finished whose run wrote its output — running,
or stopped — carries `progress`, `{said, estimated_at}`: TBtrans's account of
its k-point × energy loop in its one sentence, as its run record states it
([`model/parse.md`](?doc=model/parse.md) § 5d.1b, § 5d.5: each spin pass named, the one underway's
share done and TBtrans's estimate of its time left, each completed pass's
measured time, where it stopped), and `estimated_at` while that estimate
stands. The transmission stage carries its running point's, naming that point,
how many other points are still to come — every other point not ended,
whatever order the walk runs them in (round by round, [`engines/transport.md`](?doc=engines/transport.md) § 2a.11) — and the
last finished point in the ladder's order with its measured loop — the only
time a point still to come is judged by; nothing projects it.
The report draws it on the stage's row and the point's line ([`web/results.md`](?doc=web/results.md)
§ 2.5).

## 4. A point's digest — the DOS by region

**A point's digest — the DOS by region, read once, on your word** *(the user,
2026-10-22: "we can let the result to generate the digest - when it is in the
transport directory it can show this progress/function so user can allow it
and/or refresh it"; "no need to modify further the script side"; "make this
part of the parser of siesta engine")*. A transmission point's data file keeps its densities of states per
k-point, energy and orbital — 1.6 GB a point on Sol's AuBDTAu junction —
and reading it whole is what a report waited on: four minutes on Sol's
`/scratch` against 32 s of work (2026-10-22), the page showing nothing
meanwhile. TBtrans's files are read by the SIESTA family's parser
([`model/parse.md`](?doc=model/parse.md) § 5e), and the report takes what
each costs:

- **Opened, the report reads TBtrans's k-averaged text files** — T(E), the
  eigenchannels, the device's total DOS, the leads' spectral and bulk DOS —
  on the data file's own energies, at full precision ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8): a few
  kilobytes a point, so it opens in seconds wherever the files lie.
- **The DOS by region, and a selection's PDOS, are a point's digest's** —
  the data file's reading, kept beside it by the parser (§ 5e there), its
  device DOS averaged over the k-points per orbital. A point whose digest is
  missing or out of date has no DOS by region until it is read; every name a
  digest holds: [`model/datafiles.md`](?doc=model/datafiles.md) § 9.6.
- **Read on your word, never behind your back.** The report says, at the
  top of its DOS tab, each finished point's digest — kept, not read yet, out
  of date, or being read and by whom — with its data file's size, and offers
  **Read the DOS per orbital** for the points without one, a reading whose
  process is gone among them; while a reading runs — this tab's, another
  tab's, `summarize task`'s or another host's — each says how far it is
  (k-point *i* of *n*, since when) and the rest of the report stays in use;
  when it ends, the regions appear and a selection's PDOS is asked again.
  **Read again** reads every point's data file anew, kept or not; **Take
  over** takes a reading another host holds, whose process cannot be asked
  from here. One reading of a data file at a time, wherever it is asked
  ([`model/parse.md`](?doc=model/parse.md) § 5e). A running point's data
  file is not read: TBtrans is writing it. `summarize task` reads the ones
  missing or out of date, saying so, since the record and the data file it
  writes hold the DOS by region. The record states each point's readings
  (`digest`: each data file's, its own and its `shared/`'s — its path from
  the calculation, its state, size and claim) and whether its DOS per orbital
  is not read yet (`per_orbital_unread`: a data file whose reading is not
  whole; one with none has nothing to read) — the one answer the report, the
  data file and the export ask.
- **A point that shares energies** ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8) reads its own files and those in
  its `shared/`, each through the same parser — so a sharing point's
  `shared/` holds the finished point's text files and its digest with its
  data file.
- **Nothing on the job's side changes**: the run writes what TBtrans writes.
- **A non-polarized run's DOS is one spin channel's.** SIESTA and TBtrans
  compute one channel and treat the other as the same, and TBtrans's T and
  DOS carry no spin factor — the DOS per orbital is
  $-\mathrm{Im}\bigl[(G - G^\dagger)\,S\bigr]/2\pi$, which is
  $-\mathrm{Im}\,[G\,S]/\pi$ (`m_tbt_tri_scat.F90`); a polarized run's
  two channels are each read (§ 6, *How each DOS is made*). How the page
  draws each: [`web/results.md`](?doc=web/results.md) § 2.5.

## 5. The frame dimension

**The frame dimension** *(the record: the frames' average is the
post-process's, `frame_average.average_block`, read by
`record.collect_record`; the data file: `transport/datafile.py`; the PDOS of a
selection asked at a frame and a voltage: `record.selection_pdos`; the physics:
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md))*.
The deliverable of a calculation over a frame set is a **family** of curves,
each beside what its frame is. The record's points are (frame, voltage) pairs
([`engines/transport.md`](?doc=engines/transport.md) § 2a.9, *Both axes*),
each carrying its frame, its tokens, its frame's `customized` rows whole, and
what a bias point carries — T(E), the conductance, the current, the DOS — and
the I–V is per frame.

**What is averaged.** At each voltage, from each frame's stated weight alone:

- the frames' average $\langle T(E)\rangle = \sum_f W_f\, T_f(E)$ over every frame, and its change
  $\Delta T(E) = \langle T(E)\rangle - T_0(E)$ from frame 0's, the set's reference; at $E_F$ the averaged
  conductance $\langle G\rangle$ beside frame 0's, and $\langle \Delta G\rangle / G$ in per cent of it;

with transport's own assumptions beside the numbers, which hold for any
frames — each frame a fixed geometry computed with its atoms held still, one
set of weights at every voltage, each frame its own ground state, the DFT
alignment, the electrodes unmoved
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 7, transport's own; the user, 2026-11-26: "transport does transport
calculation and that's it"), stated where an average is taken. What holds
for frames of a vibration — the harmonic modes, the states, the electron fast
against the vibration and no inelastic step, the same state at every
voltage, a finite set's statistics — is the maker's `assumptions` row, carried
as written with the set's rows
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5).
Beside them stands **the frame set the average is taken over, cited** — the
record's `frame_set`: the structure's rows as written, each with its meaning
(a vibration's sets name the run and the result they came from in their own
rows, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5),
and the pair cited with its files' sha256
([`model/structure.md`](?doc=model/structure.md) § 2.2f) — so the average
says, in the record itself, what its maker says the weights stand for;
`null` where the citation is no frame set, one structure, as the average
then says why it has none.

**What is not derived across the frames.** Nothing else — no slope and no
curvature: a level crossing E_F within the vibration makes the transmission
jump between frames, and a difference of a few frames is then no derivative,
so a number shaped like one would mislead
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.3; the user, 2026-10-10). What is derived across them — a slope, a
curvature where the response is smooth, a ranking against another set — is
the analysis's, made on the data file (§ 6), where every frame's values sit
beside its rows. Comparing two sets — the same mode at another rule
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.3), a set against its variation in one mode — is the person's.

**The weights, and their tolerance.** The weights are read as written, every
frame's required and their sum 1 within `sampling.WEIGHT_SUM_TOLERANCE`,
10⁻⁶ ([`model/structure.md`](?doc=model/structure.md) § 2.2f's rule): their
sum and the tolerance are stated beside the average, and a calculation cannot
cite frames that break the rule
([`engines/transport.md`](?doc=engines/transport.md) § 3.1). One composed
before 2.86.0 on such frames opens with every frame's points and no average,
its `why` the rule's words and the way on — *…: no average; average the
frames at weights of your own, postprocess.averaged_at(data_file, weights)* —
told apart from a composed junction that does not read, whose frames are
counted but not read. At E_F the change in per cent is of frame 0's
conductance, none where frame 0's is zero, said (*frame 1 of 3's conductance
is zero*); `summarize` prints each voltage's averaged conductance *against
frame 1 of 3's*. A point not done is a gap in the family and the average at
that voltage waits for it — never computed from the frames that happen to be
there.

**Averaging again, at other weights.** An average over another motion than
the set's is the analysis's too: the motion toolkit gives a mode's own set's
weights for another state from each frame's coordinate
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 7), and
**transport's own door averages its data file's frames at weights a caller
gives** — `frame_average.averaged_at(data_file, weights)`, handed on by
`postprocess` as `postprocess.averaged_at`: each frame's results taken from
the data file, one per frame, and averaged at weights of the person's own, an
analysis of the results, never written into the record *(the user,
2026-11-26: "api should allow user to take results from individual frames
and assign its own weight as a post-processing and analysis - this is not
transport's own calculation")*.

- **The weights**: any finite numbers — a list, an array, numpy's own, each
  read by the one reading of a number (`units.finite_number`: a truth value
  or a text is none) — one per frame, frame 0 first, summing to 1 within the
  tolerance above.
- **Refused by name** where they are not one finite number per frame —
  naming how many it was given or the kind it was given (a `PointWeights`
  handed whole, say, not its `.weights`) — or do not sum to 1, naming the sum.
- **Each voltage by the record's own rule** (`frame_average.at_voltage`), a
  voltage whose points are not all done left out, as the record's average is.
- **Answered** `{bias_v, energy_ev, transmission, conductance_g0,
  conductance_change_percent, said, assumptions}`, `assumptions` transport's
  own, beside the numbers as the record's average states them.

`postprocess.reaveraged` joins the two, its `assumptions` transport's then
the set's, for the state it was written for
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 7) —
never written into the record. Both worked on a real calculation:
[`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
§ 3.2.

**How each frame is named.** Every frame is named by its index: *frame 2 of
3* is `f001` ([`model/atom-index.md`](?doc=model/atom-index.md) § 1, *Frames*).

## 6. The data file, `<label>.transport.nc`

**The data file, `<label>.transport.nc`** *(user, 2026-10-10: "doing a
derivative is trivial if the result are saved with these parameter and
calculation results consistently aligned and logically organized in the right
form"; "full data record with clear meaning/definition is crucial"; NetCDF
chosen the same day)*. `summarize task` writes it beside
`<label>.transport.json`, from the same composition (`record.collect_record`)
and first — a refusal (the record does not lay out on one grid) leaves the
pair the last `summarize` wrote:
the JSON is the report — what `summarize` writes for the command line, the
Results tab composing the same record on read — and the data file is the same
results on their grid, for analysis — every point's raw outputs beside
what molbuilder derives from them, each frame's weight beside its values and
its rows in the junction's structure, and each variable saying what it is. NetCDF-4, written with
`netCDF4` (declared in the molbuilder env), read by any NetCDF
reader — xarray, netCDF4, sisl — and by molbuilder's own door
(`transport/datafile.py`). It is one of the data-file framework's files
([`model/datafiles.md`](?doc=model/datafiles.md)) — each variable stating
itself, the one writer, the one door, the tables — and **every name it
holds, group by group, with what it is, is in the catalogue there**, [`model/datafiles.md`](?doc=model/datafiles.md) § 9.1;
this section says how the file is made and why; [`model/datafiles.md`](?doc=model/datafiles.md) § 7 follows a
transport calculation's files end to end.
**The calculation as groups** *(the user, 2026-11-16: "I like the idea
that each calculation has its own group, so it can separate them and look at
each data set carefully … to access the IV curve, the user could decide to
take individual points from each calculation group, or … just go for the
summary and then look at the final. This should be consistent and coming
from the same result")* — schema `molbuilder/transport-data@15`. The file
is the calculation's ladder: the junction,
each stage that runs once, each point — its device run and its transmission —
and a summary that gathers across the points what is compared between them.

A point's group is named by its frame and its voltage — `/points/v0.2`, a
frame set's `/points/f003/v0.2`, the 0 V it runs at where no bias is swept
(`task.bias_token`, `paths.frame_token`); every group and every name it
holds: [`model/datafiles.md`](?doc=model/datafiles.md) § 9.1.

**A group's path names a point on the axes it drops.** `/stages/seed` is
the stage `seed`; `/points/f003/v0.2` is `frame` 3 at 0.2 V. Each variable
keeps its one definition; inside a stage's or a point's group it runs over
the axes left, and the summary, where several owners' values sit together,
names a value by its owner where the group does not — the summary's
`device_fermi_level_ev` is `/points/v0.2/device`'s `fermi_level_ev`, its
`point_state` a point's `state`. A point group states its `frame` and `bias_v` as
variables of no dimension (a voltage is a number, never an attribute,
[`model/datafiles.md`](?doc=model/datafiles.md) § 2), and `done`.

**The summary and the points are one composition.** Each value the summary
gathers is written in the same pass, from the same record entry, as the
point's own — never computed again from the file — so the summary's
`current_a` at 0.2 V and `/points/v0.2`'s `current_a` are one number, and a
reader takes either road: `xr.load_dataset(path, group="summary")
.iv_current_a.sel(frame=0)` is the whole I–V, `group="points/v0.2"` one
calculation whole. **Every group is read alone**: it holds its own axes as
coordinates — a point's `energy_ev`, `spin`, `region`, `lead`,
`eigenchannel`, `atom`; its device run's `scf_cycle`, `charge_part` — so
`xr.load_dataset(path,
group=…)` answers a whole dataset, and `xr.open_datatree(path)` the tree.
**One shape for every transport calculation**: the same groups always; one
structure at one voltage is one point group and a 1 × 1 summary; a point not
done holds the same variables at their fill values, `done` 0.

Its axes are the framework's ([`model/datafiles.md`](?doc=model/datafiles.md)
§ 2a), each named in [`model/datafiles.md`](?doc=model/datafiles.md) § 9.1; two rules are this file's own. **The energy
grid** is the transmission's, $E - E_F$, at the full precision of each
point's `.TBT.nc` — the `.TBT.AVTRANS` beside it prints the same points to
five decimals of an eV (`f10.5`, `m_tbt_save.F90`), and a file that is not
within half that decimal of it is refused as not one run's; a point that
shares energies with a finished calculation's point, its joined grid
([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8). **The atoms are listed by user index** — the composed junction,
the engine's record in TranSIESTA's order restored through its own order
record (`Structure.restored`; [`model/atom-index.md`](?doc=model/atom-index.md)
§ 4.2, I1) — with its atom index map, so `sisl` is asked about a point's
`.TBT.nc` with this file's own `engine_atom_index`.

**Every axis is a coordinate of its own name** (a NetCDF coordinate
variable), in each group that runs over it — so a reader selects by value,
`transmission.sel(bias_v=0.2)`. **The labels of an axis's points are
coordinates beside it**, and go with the axis into each group that runs
over it. **The frame set's rows are the maker's, carried as the structure
carries them**: `/structure`'s `structure_json` is the composed
junction whole, and it already holds the structure's rows and every frame's,
each with its unit and its meaning, its `info` and its channels — so the file
writes them nowhere a second
time, and its own variables, and its naming and unit rules, are untouched.
`weight` is the frames' part's label beside `frame`, in every group over
that axis, with `weight_sum` and `weight_tolerance` beside the average. A
person reads the rows through the structure's own door, in one call —
`postprocess.frame_rows(data_file)`, a row read along the frames then one line
([`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
§ 3.2). Which labels go with which axis:
[`model/datafiles.md`](?doc=model/datafiles.md) § 9.1.

**The junction, whole** *(the user, 2026-11-16: "junction's cell should be
saved together with structure")*. `/structure` holds what the calculation
ran on, so a reader needs no other file to place an atom, in the layout every
data file shares (`ncdata.structure_vars`,
[`model/datafiles.md`](?doc=model/datafiles.md) § 3a): `cell_ang`
(`cell_vector` × `xyz`, ångström, the lattice vectors as rows, as the
composed junction states them — the same for every frame) and `axis_kind`,
each cell vector's periodicity — `periodic`, `isolated`, `transport`; which
atoms were `held`; and `structure_json`, the junction whole
(`Structure.to_dict(view=False)`) — **every label it carries among it**, the
regions' with the person's own, read back by `Structure.from_dict` and never
encoded a second time. Beside it each atom's `atom_region` — `L-electrode`,
`bridge`, `R-electrode`, or empty for an atom in none: the regions molbuilder
owns, from the junction's own (`record.device_regions`), the ones
`dos_region_per_ev` sums; molbuilder reads only the labels it owns
([`model/structure.md`](?doc=model/structure.md)).

**How each DOS is made, said in the file** *(the user, 2026-11-16: "the
meta data of netcdf should have enough capacity to explain how the dos is
calculated (or where it comes from) the user is ultimately responsible when
he/she constructs dos with selected atoms or groups (by labels etc of that
dos trace)")*. TBtrans computes a DOS only for the atoms of its device
region; a point's `dos_atom` (along `atom`, a flag) is 1 for each atom its
DOS covers, from the point's kept reading of its data file ([`model/parse.md`](?doc=model/parse.md)
§ 5e) — the fill value where none is kept. Each DOS variable's `definition`
and `source` say what it is and where it is read: TBtrans's Green-function
DOS of the device (`dos_total_per_ev`, its `.TBT.AVDOS`), the device's spectral DOS
of the states from each lead (`lead_spectral_dos_per_ev`, `.TBT.AVADOS_<lead>` — every lead's but the last, TBtrans computing none of it), a
lead's bulk DOS (`lead_bulk_dos_per_ev`, `.TBT.AVBDOS_<lead>`) — each k-averaged by
TBtrans, on the transmission's energies at the settings the `template`
states — and `dos_region_per_ev`, the DOS per orbital of the point's digest
(`<label>.TBT.digest.nc` beside its `.TBT.nc`) summed over the orbitals of
the atoms whose `atom_region` is that region and whose `dos_atom` is 1
(`tbtnc._by_label`); each says its spin — a non-polarized point's one
spin's, a polarized point's up + down — and `dos_total_by_spin_per_ev` each
channel's own. **A DOS summed over atoms a person chooses — by index, by
label, by region — is that person's construction**: the file says what it is
made from — each atom's region, the junction whole with every label it
carries, which atoms a point's DOS covers,
where its DOS per orbital is — and sums nothing over a selection of its own;
the report's PDOS of a selection is computed on request and never written
(*PDOS of a selection*, [`web/results.md`](?doc=web/results.md) § 2.5).

**A PDOS of the atoms you choose, from the files** *(the user, 2026-11-16:
"go with option 3, and allow mixed selections")*. The DOS per orbital stays in each point's digest, beside its `.TBT.nc` —
gigabytes over a sweep of a large junction, never copied into this file —
and the data file says where it is and what each orbital is:

- **each orbital, once, in `/structure`** — along `orbital`, the device
  run's basis in its own order (the same at every point: one junction, one
  basis): `orbital_atom` (the atom it sits on, by user index, `atom_index`),
  `orbital_n`, `orbital_l`, `orbital_m`, `orbital_zeta` and `orbital_type`
  (`s`, `px`, `py`, `pz`, `d…`, the words a selection's orbital menu uses,
  `tbtnc.ORBITAL_TYPES`), from the `.ORB_INDX` of the device run the
  transmission gathered — the one orbital index the report's PDOS reads too
  (`record.device_orbital_index`, `tbtnc.basis_table`); where none is there
  or it does not read, the table is empty and `/structure`'s
  `orbitals_why` says why — the file is written all the same;
- **each point names its digests and the reading they are** —
  `dos_per_orbital_files`, the path of each from the data file's folder (a
  polarized point's two, `TBT_UP` and `TBT_DN`; a point that shares
  energies, its `shared/` one's too) and the `.TBT.nc` version each states,
  its size and modification time when it was read
  ([`model/parse.md`](?doc=model/parse.md) § 5e) — named **only where every
  reading of the point is kept and the DOS was read from each** — one
  decision, the record's (`record.collect_record`, `readings_kept`), which
  the data file and the export both read: a reading in part, one spin or
  one side of a shared grid, is no PDOS. A digest is trusted as **the
  reading this file was composed from**: one stating that version is read, with no `.TBT.nc` beside it —
  an export's zip carries none — and one stating another is refused, the
  way on said: summarize or export again; one whose atom index map is not
  the junction's is refused too. No checksum: the HDF5 library stamps
  a file with the time it is built, so the same content reads as another
  sha256 ([`model/datafiles.md`](?doc=model/datafiles.md) § 2b).

**`postprocess.pdos(data_file, point, *, atoms=None, labels=None,
regions=None, orbitals=None)`** — the PDOS of a selection at one point (`"v0.2"`,
`"f003/v0.2"`, the point group's name), **a mixed selection**: atoms by user
index, every atom carrying a label as the junction writes it (matched as
written, never interpreted), every atom of a region molbuilder owns —
their union, an atom named twice counted once — narrowed to one orbital
type (every orbital, unsaid). Answered by the transport package (`tbtnc.pdos_from_files`), it reads
the selection against `/structure`, the point's digest through its door
(`tbtrans_nc.kept_at`), and sums with **the one function the
report's PDOS of a selection sums with** (`tbtnc.summed_pdos`), a point
that shares energies joined as the report joins it, so a notebook's curve
is the page's. It answers as `reaveraged` does, a dict — `energy_ev`,
`pdos` in `1/eV`, and the construction whole: the selection as asked (each
part), the atoms it made, those it named outside the device region (no DOS,
not counted), the orbital type, the digests read, the point, and that the
sum is the person's selection — a polarized point's two channels summed, as
the report's; xarray or pandas take it in a line, and molbuilder carries no
xarray of its own. **Refused by name** (`tbtnc.pdos_from_files`,
`tbtnc.summed_pdos`), each with its way on:

- a point the file does not hold, or a point not done;
- a selection that is empty, a user index out of range, a label no atom
  carries, or a region not one of the three;
- a point whose readings were not all kept when the file was written (its
  digests named nowhere);
- a digest the file names that is not the reading it was composed from —
  gone, read again since, damaged, or stating no user index — or whose atom
  index map is not the junction's;
- a digest that holds no device DOS (the run was not asked for it,
  `TBT.DOS.Gf`);
- an orbital type where the file holds no orbital table (its
  `orbitals_why`), an orbital-type name not among those allowed, or one the
  selected atoms' basis does not hold;
- no selected atom in the device region, where TBtrans computes the DOS.

A chart's export of a selection's PDOS writes the
curves the page drew (`chartdata.data_file_bytes`), which the report summed
with this same function (`tbtnc.summed_pdos`).

**The file states its engine** *(the user, 2026-11-16: "transport can also
save siesta version where appropriate in the meta data")*: its `source` is
*computed by SIESTA 5.4.2 in the calculation's runs — its TranSIESTA and
TBtrans —*, each version where runs state more than one, *its version not
stated by its output* where none does (`ncdata.state`), the same in the
root's `engine_version` and each run's group its own. Every variable's words
and the file's own statement — its `title`, its `schema`, the molbuilder that
wrote it — are the framework's ([`model/datafiles.md`](?doc=model/datafiles.md)
§ 2, § 2b), and the records the root keeps as they read when it was written
— description, template, job request, provenance, the I–V's treatment, what
is said of the weights and what the average assumes, the Fermi levels'
frames, each run's SCF tolerances — are listed in
[`model/datafiles.md`](?doc=model/datafiles.md) § 9.1, *`/`*.

**Reading it in a notebook, or a script** — the post-processing document,
[`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md):
every file a transport calculation holds and what each is for, and worked
examples — T(E), the I–V, the frames' average and the convergence from this
file with xarray; its CSV export with pandas; the points whose DOS per orbital
is not kept; a selection's PDOS from a point's kept reading, and from its
`.TBT.nc` with sisl — each saying which index its atoms are listed by and that
it counts from 0, through the one layer every reader of a file shares
(`from molbuilder.postprocess import parse, atom_index_map`;
[`model/atom-index.md`](?doc=model/atom-index.md) § 5.4). Every example runs on a
real calculation before it is written there — a junction its sort reorders
and a frame set among them, so each example's indices mean what it says.
The Results tab links to it beside its Export and in the Device view's
line on which index its atoms carry ([`web/results.md`](?doc=web/results.md)
§ 2.5).

## 7. Export — the data file, and the same as tables

**Export — the data file, and the same as tables** *(the user, 2026-10-22:
"export data for all the results in the transport data including convergence
data, in format of csv and netcdf (whcih allows meta data and calclation
specifics)"; the choices answered the same day: from the report and the
command line both, composed fresh on request, CSV as long tables with a
description, and a ladder with no point done exporting what exists; the user,
2026-10-23: the data file holds every result, and "the export should only
contain information that is already processed")*. Every
result a transport calculation holds — T(E) per point and spin, the
conductance, the currents and the I–V, the DOS and its parts, the
eigenchannels, the frames' average, every stage's facts and every SCF history —
leaves it in one of two forms, **composed from the calculation as it stands
when asked**, through the one composition the record and the data file read
(`record.collect_record`, as the Results tab reads a ladder in progress) and
the data file's own writer (`datafile.data_file_bytes`): a ladder in progress
exports too, each point not done at the fill value (`done` 0) — before any
point is done, the stages' facts and every SCF history, the transmission's
tables empty. **An export reads no data file whole and writes nothing into
the calculation's folder**: it holds what is already there — TBtrans's
k-averaged text files and each point's kept reading
([`model/parse.md`](?doc=model/parse.md) § 5e), and, for a point whose
reading is not kept, the energy list alone of its `.TBT.nc` (§ 5e's small
read); what a status read of a run records of how it ended (`runs.concluded`,
[`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 12) is the run's, not the export's. A finished point whose DOS per
orbital is not kept exports without its DOS by region, `dos_per_orbital_reading`
saying why in its words, and the export **says how many points that is and
how to read them** — the DOS tab's *Read the DOS per orbital*, or `jobset
summarize task`. The data file `summarize task` writes stays its
deliverable.

- **NetCDF** — `<label>.transport.nc`, the data file above as `summarize
  task` composes it from what is kept now — without reading a point's data
  file first, so a point whose DOS per orbital is not kept is without its DOS
  by region, as said above: every variable with its units, definition and
  source, the calculation's specifics as its attributes.
- **NetCDF with the DOS per orbital** — asked with the NetCDF form (the
  Export's *NetCDF with DOS per orbital*, `--dos-per-orbital`,
  `dos_per_orbital=1`): a
  folder `<label>.transport-netcdf/`, one zip as a download — the data
  file and, at the paths its points name (`dos_per_orbital_files`), each
  digest of a point whose readings are all kept, its bytes copied and never
  read — so `postprocess.pdos` answers from the folder anywhere; a point
  whose readings are not all kept is said, as above. The NetCDF files are
  stored in the zip as they are, compressed inside already.
- **CSV** — the same variables as tables, laid out by the rule every data
  file's tables follow ([`model/datafiles.md`](?doc=model/datafiles.md) § 5,
  `ncdata.as_tables`): one long table per set of axes in each group, under
  its path (`summary/frame_bias_v_energy_ev.csv`, `structure/atom.csv`, …),
  and a `README.txt` holding the file's attributes — the calculation's
  specifics — and every column's words. It carries no digest: a PDOS is read
  with the data file beside it.

**Asked three ways, one composition** (`transport.export`, composed by the
one composition every way to an export takes,
`calculation_export.asked_export`, [`model/datafiles.md`](?doc=model/datafiles.md)
§ 5a), so all three give the same files — the whole calculation, whichever
file or folder of it is named: the calculation's **Export** in the Results tab's top line
(*NetCDF* · *NetCDF with DOS per orbital* · *CSV*), a download
(`GET /api/export`, [`web/results.md`](?doc=web/results.md) § 2.5;
handed over by the file layer's export door, `projects.downloadExport`) — the tables as one zip,
`<label>.transport-csv.zip` — the points whose DOS by region is not in it
said beside the buttons; **`molbuilder
jobset export --bundle <calc> --format csv|netcdf [--dos-per-orbital] --to
<folder>`** and a script's `postprocess.export(calc, folder, fmt=…[,
dos_per_orbital=True])`, written into the folder named — the tables as a folder, `<label>.transport-csv/`, the data
file with its digests as `<label>.transport-netcdf/` — the same points said on its
line — what the door refuses, what its line says, and that the calculation's
ledger has no line of it: [`model/datafiles.md`](?doc=model/datafiles.md) § 5a.
**Refused by name**, beyond the door's own: a form that is not one of the
two, and the DOS per orbital asked with the CSV form (its row's one form,
[`model/datafiles.md`](?doc=model/datafiles.md) § 5a); one whose results do
not lay out on one grid — the data file's own refusal (`DataFileError`), in
its words.

## 8. The report, stage by stage — and the device's charges

**The report, stage by stage** ([`model/parse.md`](?doc=model/parse.md) § 5d).
Each stage has its run record — computation, setup with what the engine used,
the deck, the verdict — and the transport record composes the five stages'
records and adds the science:

| stage | the science it reports | the symptoms it watches |
|---|---|---|
| seed | the converged energy and E_F of the periodic junction | as any SCF |
| electrode_L · electrode_R | each lead's E_F, shown as its run computed it — T(E)'s energies are measured from the device's | as any SCF |
| device | the **NEGF** phase's energy, E_F and iterations — never the periodic initialization's, and the energy never compared across biases or calculations (the manual: TranSIESTA's energies *"are not to be trusted"*, [`engines/transport.md`](?doc=engines/transport.md) § 1.1); the charge distribution region by region (D · E1 · C1 · E2 · C2, below) and, at each voltage, the bridge's change against 0 V, $D(V) - D(0\ \mathrm{V})$; the contour and pole count TranSIESTA used | as any SCF; the device's own symptoms ([`model/parse.md`](?doc=model/parse.md) § 5d.6) are not judged yet ([`plans/plan.md`](?doc=plans/plan.md), *After the finish line*: a transport point's SCF trouble signs) |
| transmission | T(E_F) and the conductance — $G = G_0 \cdot T(E_F)$, or $(e^2/h) \cdot (T_\uparrow + T_\downarrow)$ per spin channel when polarized — with energies relative to E_F by TBtrans's own convention (asserted by the record, `energies_relative_to_ef`; not measured against the output — § 3); T(E) per spin channel; the window, points and transmission k-point grid; the eigenchannels and the DOS; the I–V with its treatment named ([`engines/transport.md`](?doc=engines/transport.md) § 2a.10), its current **the junction's total** (§ 10) | the run's end, and the channels it wrote |

**The device's charges, region by region** *(user, 2026-10-24: "explain what
each region contains")*. TranSIESTA prints how the device run's electrons
divide among its regions — once as its NEGF loop begins, then a `ts-q:` row
every NEGF cycle (`ts_charge.F90`). Its regions are molbuilder's labels:
**the electrode blocks are exactly `L-electrode` and `R-electrode`** — each
`TS.Elec` block's `used-atoms` is its label's atom count, at the start and the
end of the cell — and **the device region is the `bridge`**: the molecule and
the metal atoms relaxed with it, everything between the two blocks.

*A Mulliken population* [`Mulliken1955`]: in a basis of atomic orbitals that
overlap, the electron count is $N = \sum_{\mu\nu} \rho_{\mu\nu} S_{\nu\mu}$ — the density matrix times
the overlap, summed over every pair of orbitals $\mu, \nu$. Each pair's term is the
electrons that pair holds. A pair on one region counts to that region (its
**net population**); a pair with one orbital on each side of a boundary is
**overlap population** — electrons in the bonds across it, which belong to
neither side alone (Mulliken's own convention gives each side half, the
**gross population**). The split depends on the basis: a population, not an
observable.

| column | the orbital pairs it sums | in words |
|---|---|---|
| `D` | both on the bridge | the bridge's net population — the molecule and its gold together |
| `E1` · `E2` | both on the left · right electrode block | each electrode's net population |
| `C1` · `C2` | one on an electrode block, one on the bridge | the overlap population across each electrode's boundary with the bridge — the Au–Au bonds between the last fixed layer and the first bridge layer |
| `O` | the rest — chiefly one electrode block with the other, which touch across the periodic boundary of the cell | other |
| `B` | both on buffer atoms — the `buffer` label's, padding outside the electrode blocks ([`engines/transport.md`](?doc=engines/transport.md) § 4); printed only where the junction has some | taken out of the NEGF region |
| `dQ` | the sum of all, less the neutral count (`target`) | the charge the open boundaries did not conserve |

**Each NEGF cycle's `ts-q:` line** — what the record and the data file read,
row by row and the last for the run (`device_charge_e`, `device_scf_charge_e`)
— prints `D`, each `E` and `C`, and `B`, **but no `O`** (SIESTA 5.4.2
`ts_charge.F90`, `TS_Q_INFO_SCF`); its `dQ` is the whole cell's all the same,
`O` among it, so a row's columns do not sum to its `dQ`. `O` is printed only
in the closing *Charge distribution* block, which the record does not read.

**Measured on AuBDTAu at 0 V** (Sol, 312 atoms, 5740 valence electrons —
Au with 19; 75 gold atoms in each electrode block; the bridge 150 gold atoms
and the 12-atom BDT): at the switch D 2883.355, E1 1418.410, C1 6.659, E2
1418.411, C2 6.658, O 6.508; after 34 NEGF cycles D 2883.510, E1 and E2 the
same to the last printed digit, C1 6.567, C2 6.565, O the same, dQ −0.031.
The bridge's gross population, $\mathrm{D} + \tfrac{1}{2}(\mathrm{C1} + \mathrm{C2}) = 2890.0$, is its atoms'
neutral count ($150 \times 19 + 40$).

**What each number is for:**

- **At 0 V the change from the switch is a check of the calculation, not a
  process.** The electrode blocks are held at their starting density
  (`TS.Elecs.DM.Update`, `cross-terms` by default with bulk electrodes: only
  the bridge and the boundary terms are updated), so the only change is in
  D and C, and their sum is dQ — the number TranSIESTA's own convergence
  test reads (`ts_scf_dq_converge`), which the device row shows. The
  molecule–metal charge transfer is already in the periodic start, whose SCF
  binds the molecule to the gold; opening the boundaries should move little.
  A large change says the metal layers in the bridge screen too little, or
  the periodic Fermi level is a poor reference for the open system — the
  manual's two causes (`TS.dQ`). The +0.155 on D and −0.186 on C above are
  the population shifting across the gold–gold boundary.
- **At a voltage, $D(V) - D(0\ \mathrm{V})$ is a result**: the electrons the bias moves
  onto or off the bridge, the charging that shapes the potential drop — an
  asymmetric or weakly coupled junction charges this way. The report shows it
  beside each voltage's device facts, and the data file carries it
  (`device_d_change_from_0v_e`): each the last NEGF cycle's D, less the same
  frame's at 0 V — **a 0 V point finished and converged**: one that failed or
  finished unconverged is no reference, and no voltage of its frame states
  one; 0 V itself states 0. A device that runs once — a single bias, the
  low-bias approximation — ran at 0 V and is its own. It is the bridge's net
  Mulliken population — the molecule and the bridge's gold together, in this
  basis.
- **Only a frame's first voltage starts from the periodic density**; each
  later one starts from the NEGF density of the closest voltage computed
  before it in its frame ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11; [`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 2.10, the hydrogen chain's step 4), so its own starting charges are that voltage's — which is
  why every voltage is measured against the frame's 0 V point, never its own
  start.

## 9. The device's charge, its reference energy, and `TS.dQ`

**The device's charge, its reference energy, and `TS.dQ`** *(the user,
2026-11-08: "expose the option … because it is a valid parameter that the
user should be able to setup")*. What TranSIESTA does, and what was measured:

- **A charge excess, in the manual's words**: the non-neutral charge in
  TranSIESTA cycles is *"an incorrect screening towards the electrodes"*,
  *"an incorrect reference energy level"*, or *"a combination of the above,
  this is the typical case"* (`TS.dQ`, [`SiestaManual542`]). The charge check
  (`ts_scf_dq_converge`, [`engines/transport.md`](?doc=engines/transport.md) § 2a.13) counts the device converged only when its
  `dQ` is within the tolerance; one that never is runs to its cycle cap
  (`MaxSCFIterations`) and ends `SCF_NOT_CONV`.
- **Where the device's reference energy comes from.** The device's run begins
  with an ordinary periodic SIESTA SCF of its own cell — `TS.SCF.Initialize`
  `diagon`, TranSIESTA's default — and *"in TranSIESTA the Fermi level is
  calculated from the SIESTA SCF"*, which *"corresponds to a periodic
  calculation and not an open system calculation such as NEGF"* (manual,
  `TS.dQ`). That start samples one k-point along z ([`engines/transport.md`](?doc=engines/transport.md) § 0.2), whatever density
  it begins from: a seed sampled with 40 k-points along z gave the device the
  same E_F and the same `dQ` (scratch runs, 2026-11-08). Each lead sits at its
  own chemical shift from this reference (0 at 0 V, ±V/2 under bias), its own
  E_F read from its `.TSHS`. With `TS.SCF.Initialize transiesta` the device
  starts without the periodic SCF, its reference the leads' average
  (`TS.Fermi.Initial`) — in the manual's words, *"highly experimental"*.
- **Measured at 0 V**, beside the manual's *"typically less than 0.1 %"*:

  | junction | `dQ` | of its electrons |
  |---|---|---|
  | Au–BDT–Au (§ 8) | −0.031 of 5740 | 0.0005 % |
  | the 22-atom hydrogen chain, single-ζ | −0.013 of 22 | 0.06 % |
  | the same chain, DZP | +0.040 of 22 | 0.18 % — its periodic start at E_F −3.910 eV, the leads at −4.216 eV (the two frames agree here to 0.6 meV, the start's `ts-Vha`); its density stopped changing, and its 1000 cycles ended `SCF_NOT_CONV`. With the charge check's tolerance raised to 0.05, the same device converged and its transmission read T(E) = 1 across ±2 eV |
  | the same, `TS.dQ fermi` | +0.0078 of 22 | 0.035 % — E_F moved to −4.158 eV, converged in 150 cycles under the default tolerance |

- **What each `TS.dQ` choice does** (SIESTA 5.4.2 `ts_dq.F90:75–86`):
  **`none`**, TranSIESTA's default (`TS.ChargeCorrection`, then `TS.dQ`,
  `'none'` when neither is given, `ts_dq.F90:75–76`), corrects nothing;
  **`fermi`**, once `dDmax` and `dHmax` are within 50 times their
  tolerances (`TS.dQ.Fermi.Scale`, `ts_dq.F90:99`;
  `siesta_forces.F90:432–445`), moves the device's E_F inside each NEGF
  cycle — a first estimate $\mathrm dE_F = -0.8\,\mathrm dQ / Q|_{E_F}$
  (`TS.dQ.Factor`, `ts_dq.F90:421`), then a cubic spline through that
  cycle's trial levels, each a full open-boundary solve, the shift capped
  at 1.5 eV (`TS.dQ.Fermi.Max`) — until the charge is within 0.01 electrons
  (`TS.dQ.Fermi.Tolerance`, `ts_dq.F90:30`; `m_transiesta.F90:240–373`),
  and while it is not, holds the cycle unconverged whatever
  `TS.SCF.dQ.Converge` and its tolerance say (*"SCF cycle continued due to
  TranSiesta charge deviation"*, `siesta_forces.F90:446–452`);
  **`buffer`** places 0.8 of the excess on the buffer atoms after each
  cycle (`ts_dq.F90:177–182`) — the junction's `buffer` label ([`engines/transport.md`](?doc=engines/transport.md) § 4) — and
  TranSIESTA stops when there are none (*"Charge correction can not happen
  in buffer as no buffer atoms exist"*, `m_ts_options.F90:1038–1043`).
- **What the manual says of the correction**: *"recommended to only use
  charge corrections for 0 V calculations"*; *"the SCF cycle typically gets
  corrupted resulting in many more SCF cycles"*; of the tolerance, *"a too
  high tolerance may heavily influence the electrostatics of the
  simulation"* (`TS.SCF.dQ.Tolerance`); and of the screening cause, more
  electrode layers, checked by starting the device with `TS.Elecs.DM.Init`
  `diagon` and with `bulk` and comparing the charges.
- **A later voltage carries its reference over**: it starts from the closest
  point's `.TSDE` with no periodic SCF ([`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 2.6), and the file carries that
  run's E_F. Measured: a 0.2 V point started from the `fermi`-corrected 0 V
  point's `.TSDE`, itself run with `none`, began and ended at E_F
  −4.1573 eV, `dQ` 0.0078, converged in 10 cycles.

**The setting, `ts_dq` — `TS.dQ`, on the device.** The three choices above,
`none` by default — TranSIESTA's own — written as chosen at every voltage the
device runs ([`engines/transport.md`](?doc=engines/transport.md) § 2a.13).

**Three settings move an energy, and they answer different questions.** The
one that could be mistaken for this is the planned correction to a junction's
levels ([`plans/plan.md`](?doc=plans/plan.md), *After the finish line*: corrections to a junction's electronic structure; `TBT.dH`):

| | `TS.dQ fermi` | δH — `TBT.dH` (planned) | `TS.Elec.<>.delta-Ef` (not offered) |
|---|---|---|---|
| program, stage | TranSIESTA, the device | TBtrans, the transmission only | TranSIESTA, the device |
| what it moves | the device's reference energy, E_F | a term added to the converged device Hamiltonian, $\mathbf H \leftarrow \mathbf H + \delta\mathbf H$ (`tbtrans.tex`), e.g. the molecule's levels alone | one lead's E_F, by a stated amount: $\mu' = \mu + \delta E_F$ |
| self-consistent | yes — inside the NEGF cycle | no — the device is not run again | yes — a lead's chemical potential |
| where its source places it | the manual (`TS.dQ`): a non-neutral charge from *"an incorrect reference energy level"* | semi-local DFT places frontier levels too close to E_F ([`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 1, the caveat); DFT+Σ, a rigid shift, a gate scan | the manual: *"only makes sense for semi-conducting electrodes"* |

They meet at one place: T(E)'s energies are measured from the device's E_F,
which TBtrans subtracts (above, *the Fermi levels*), so a δH's targets are
taken against the E_F the device converged with — corrected, when `TS.dQ
fermi` ran.

## 10. The current is the junction's total

**The current is the junction's total, and says so** *(user, 2026-10-03:
"make sure the result presentation, data record and the summary/comments
clearly explain what is what")*. TBtrans prints one spin channel's current —
its Landauer integral is $I = \frac{e}{h}\int T(E)\,[f_L(E) - f_R(E)]\,dE$, with no factor 2 for spin
(`m_tbt_save.F90`) — while the conductance beside it is in $G_0 = 2e^2/h$, both
channels. So the record's `current_a` is the total: **twice the printed figure
for a non-polarized calculation**, and the sum of the two channels for a
polarized one, each as TBtrans printed it (empty when it printed only one) —
but for a transmission point whose energies two runs computed, whose current
the record integrates by TBtrans's own rule over the joined grid, saying so
(`current_from`, [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8).
The figures TBtrans printed stay beside it, **by channel** (`printed_a`:
a non-polarized point's one, `unpolarized`; a polarized point's `up` and
`down`; none for a point that shares energies),
the spin each point ran with is the one its own deck states (`spin`) and
whether the calculation is spin-polarized the record's one answer
(`polarized`), and the record says in words what each number is
(`current_means`) — and so do the table `summarize` prints and the Results
tab, under the I–V. A polarized point's each channel's current
(`current_by_spin_a`) is TBtrans's printed figure, or, for a point that
shares energies, one channel's integral by the same rule
(`record.channel_current`) — and the I–V's each spin (`current_up_a`,
`current_down_a`) the same, or under the approximation each spin's own
integral of its T(E, 0),
$I_\sigma = (e/h) \int T_\sigma(E, 0)\, [f(E - eV/2) - f(E + eV/2)]\, dE$. Each of the I–V's notes is placed by its frame and
voltage (`notes`: a voltage whose window reaches past the slice's, or a
frame whose 0 V point has not run, its voltage `null`) — one form for the
page, the table `summarize` prints and the data file.

## 11. How the report is composed — on read, from what was gathered

**Shown, not listed**: each stage's convergence is drawn by the SCF plots the
trajectory viewer uses, and T(E) per bias point and channel, the I–V, the
device DOS, each electrode's spectral and bulk DOS and the eigenchannels are
plots — the transmission deck asks TBtrans for all of them.

**Composed on read, so a ladder in progress has a report**: the transport
record is composed from whichever stages' records exist, each time it is read.
The Results tab opens it at the calculation's root through its description,
`task.json` ([`web/results.md`](?doc=web/results.md) § 0.1) — there from `molbuilder describe` on;
`<label>.transport.json` is what `summarize task` writes for the command line.
**The provenance is what was gathered**, read from each stage's `.gathered-from`
— never the newest run by file time — and, for a sweep's points, what each
started from, read from each point's `.continued-from`, and each point taken over,
read from its run's index (`taken_from`) — said taken over, never started from ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11). The device
facts shown beside each transmission point are **the device run that point
gathered**, as its own `.gathered-from` names it (`record.gathered_device_runs`):
a point taken over by a warm launch keeps the device run it was computed on,
whatever the new run gathered, so one transmission run's points may name two
device runs — the device stage then says so, and its own run is its first
point's (`record.gathered_device_run`).
**A record that does not read is said, never the whole report refused**: a
`.gathered-from`, a run's own records or its copy note that does not read is
said on its stage (`unreadable`, every such sentence kept beside the others,
shown beside the stage's state) and, for a stage's own `.gathered-from`, on its
line of the provenance chain; a device stage whose gathered run's records do
not read is *unreadable*, each of its points read by the run door.
The composed junction that does not read — its pair edited by hand, say — is said where the report draws it (`junction_unread`, in its reader's words), the curves drawn beside it; a selection's PDOS and the data file, which name its atoms, refuse in those words, so `summarize task` says it, and so does a launch of its points. Every reader of the junction beyond its own module takes what reading it can raise from one door (`rung.compose_refusals`). A point whose deck's record of what it shares does not read is not done ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.2), said on it alone in its reader's words; the composed junction names its own way back: the state saved before the edit.
A run copied in from a finished calculation is read as any run, its
`.copied-from` naming the run that computed it ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 6).
