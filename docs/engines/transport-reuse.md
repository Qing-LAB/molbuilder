# A transport calculation that reuses a finished one

**Role:** contract
**Domain:** engines → transport
**Companions:** [`engines/transport.md`](?doc=engines/transport.md) (the calculation: § 1.2 what each change
re-runs and what it reuses, § 2a.11 the directory structure and a run's
points, § 6.1 the gather whose question this asks);
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) (a run of
points, its operations — a point taken over among them);
[`execution/job-system.md`](?doc=execution/job-system.md) (prep, launch,
every refusal and its way on); [`engines/transport-results.md`](?doc=engines/transport-results.md) (what a calculation reads
back, a run copied in among them); [`engines/transport-tab.md`](?doc=engines/transport-tab.md) (the Transport tab, where a
calculation is described).

Part of the transport family; start at [`engines/transport.md`](?doc=engines/transport.md) § 0.

**What this contract owns.** A new transport calculation, in a folder of its
own, that reuses a finished one: the rule that decides what is copied in and
what is taken over (§ 1); the workflow (§ 2); describing it (§ 3); what may
change and what is fixed (§ 4); a frame set of the same junction (§ 5); prep's
copy (§ 6) and its manifest (§ 7); a transmission point's energies, each
computed once (§ 8); what is never copied (§ 9); what it gives and costs
(§ 10); the page (§ 11); what stays the person's (§ 12); and what it adds to a
calculation (§ 13).

*(The user, 2026-10-22: "a mechanism where we can cite a finished task … and
then say, hey, I want to expand this a bit, or I want to tune certain
parameters that would be able to use the existing, some of the heavy cost
calculation result"; "a separate directory that cites the original one or
copy things over if I need to, and then continue that transport calculation
… don't overcomplicate it"; "I don't mind to occupy a bit more space if it
saves time … As long as it's logically separated from the old run, we don't
intend to overwrite the old run"; "did you consider how to add UI support for
this additional feature?")*

---

## 1. The rule — what is copied in, and what is taken over

A finished transport calculation answered one question: one window, one list
of voltages. **A wider question is a new calculation, in a folder of its own,
that reuses the finished one.** It starts as the finished calculation's
description; you change what the new question asks; its prep **copies in**
every group the finished calculation already computed, and the rest runs here
— a stage of points **taking over**, at its first launch, the points already
computed. What is reused is copied, and every record in the new calculation
names a run of its own, so it reads, launches and restores as any calculation
does. The finished calculation is never written by it. [`engines/transport.md`](?doc=engines/transport.md) § 1.2 says what each
change re-runs; this section says how the new calculation reuses the rest.

> **The rule.** A group is **copied in** when, for each of its members, the
> finished calculation's newest run of it:
>
> 1. has ended, and holds every result this calculation describes, each
>    done — a stage of points: every point it describes, a run holding more
>    leaving the rest behind; a stage this calculation runs once, where the
>    finished one ran points: its point at the first frame and 0 V;
> 2. ran **the same calculation** as the deck this calculation renders for it
>    now —
>
> and only when every stage the group takes inputs from is copied in too.
>
> A point of a stage prepared here is **taken over** from the finished
> calculation on the same terms, one point at a time.
>
> The question is the gather's own ([`engines/transport.md`](?doc=engines/transport.md) § 6.1: the
> newest run, finished or done; the same engine input as this calculation's
> deck — the one its prep renders, deciding what is copied in, and the one
> prep wrote, at the first launch that takes a point over —
> `deck_record.same_calculation`), and one door asks it of a run of either
> calculation — for the gather, for a group copied in, and for a point taken
> over.

**Every stage it takes inputs from** closes the rule over the ladder: the
device is copied in only with the seed and leads it was computed from, the
transmission only with its device and leads — so a change that re-runs a lead
(`electrode_kz`, [`engines/transport.md`](?doc=engines/transport.md) § 1.2) re-runs everything computed from it, though the
device's and the transmission's decks do not change. Within the finished
calculation every run of a launched stage ran the same calculation
([`execution/job-system.md`](?doc=execution/job-system.md), *Every refusal,
and its way on*, R-P5: a launched stage's deck, rendered now, is not the
same calculation its runs ran), so a stage that is the same calculation is the same in
every run of it.

## 2. The workflow, step by step *(the user, 2026-10-25: "show workflow"; "no jargon, no cryptic language")*

You have a transport calculation that finished — call it **O**. You want a
new one that asks more of the same junction: more voltages, a wider or finer
energy window, other device or transmission settings, or the junction at
several geometries (a frame set). The new calculation
lives in a folder of its own and copies from O what O already computed. O is
only read, never changed.

```text
 O  finished: the seed, both leads, the device and the transmission all ran
 |  to their end
 |
 |  (optional) a frame set: the junction at several geometries, its first
 |  frame exactly O's junction
 v
 1  DESCRIBE the new calculation as an extension of O
      command line:  molbuilder describe --calculation transport --reuses O
                         [--slot junction=<the frame set's .xyz>]
                         [--bias ...] [--window LO,HI [--finer N]]
      Transport tab: "Choose junction..." and pick O's folder; change the
                     voltages, the window, the device's or the
                     transmission's settings; if you want, "a frame set of
                     it" and "Choose a frame set..."; press "Describe this
                     calculation"
      -> the plan: what will be copied from O, what will be computed new,
         and why
 |
 2  PREP the new calculation          (the folder's state is saved first)
      molbuilder jobset prep task --group 1 --group 2 --group 3 --target <machine>
      -> each stage O already computed as this calculation would is copied
         from O, and the plan names each: the seed and both leads; the
         device and the transmission too when you only removed voltages,
         took one geometry where O ran a frame set (O's first frame is
         used), or chose the low-bias approximation; with a new energy
         window the device is copied and the transmission is computed at
         the new energies
 |
 3  LAUNCH the stages that were not copied, in order (usually the device,
    then the transmission)            (each one's first launch saves the
                                       folder's state first)
      -> every result O already has -- the same voltage at the same frame,
         computed the same way from the same inputs -- is taken over
         from O; every other one is computed, and the launch says why
 |
 4  SUMMARIZE -> one record with every voltage and every frame, each
                 saying whether it was taken over from O or computed here
```

**Which of O's results can be used.** Only O's newest run of each stage,
and only a result — one voltage at one frame — that finished in it. A stage
is copied when every result you ask of it finished there, even if the run
failed on a result you no longer ask for; otherwise the results that did
finish are used one by one, and the rest are computed. **The plan warns of
every result of that run that did not finish** — asked or not — naming it
and how it ended: a voltage that does not converge can mean a problem in the
physics or in the parameter choices, which the results that did finish were
computed with too *(the user, 2026-10-25: "A, keep it as built, but with
warning of unfinished points because this could indicate problems in
physics or parameter choices")*. A stage is copied only from a run that
has ended. While O's newest run of a stage of points is still going, the
points it has finished are taken over at this stage's first launch and the
rest run here; when it already holds every point asked, the launch refuses
— prepare again once it has ended, and the stage is copied in. An older run never stands in for a
newer one that failed, is still running, or was never started: launch that
stage of O again first. The plan names, for every result, the run it comes from, or
why it is computed again: the run failed, is still running or was never
started; a setting differs, each named; or what it was computed from is not
the same.

**Without a frame set**, the extension uses O's junction as O ran it. **With
one**, the frame set's first frame must be O's junction — the same atoms in
the same order at the same places, the same cell, the same electrode, bridge
and buffer labels. Which atoms are held fixed may differ: a vibration
usually holds more. The first frame can then reuse O's results — when O
computed it the same way, which the plan says — and the other frames are
computed (*A frame set of the same junction*, below).

**What never happens.** O is never written. Describe and prep start no
calculation. A result is never reused because it looks close: only when it
is the same calculation.

## 3. Describing it

```bash
molbuilder describe --calculation transport \
    --reuses AuBDTAu/transport/lowbias_local \
    --bundle AuBDTAu/transport/lowbias_wide
```

writes the new calculation's three statement files from the finished one's
records as they read now: its `task.json` — the junction citation,
`swap_electrodes`, the bias list, the stages, the run and so its **label** —
its template, and its job request with its run cards and groups; `reuses`,
the finished calculation's folder, tree-relative ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1).
**Its first prep takes the rest** *(the user, 2026-11-02: "option B yes")*:
the **composed junction** — `junction.xyz`, its sidecar,
`slot-provenance.json` and, for a cited run, its deck — read from the finished calculation's record by the
composition's one reader and written here by its one writer
(`compose.load_compose_record`, `compose.write_compose_record`;
`gather.composed_for_prep`), so the junction is the finished one's, atom for
atom, and is not composed again; and its **pseudopotentials**, `pseudos/`,
taken from the finished calculation's before any other source
(`reuse.carry_pseudos`), so every deck reads the files the finished runs
read. Until that prep, every reader asks the one door for the junction the
calculation has or will have (`rung.junction_record`) — the reuse decision,
its manifest and its frame count among them. A flag beside
`--reuses` sets what it sets on any describe — the voltages, the treatment,
the window; voltages typed with no treatment keep the finished calculation's,
as the Transport tab does — and one naming what the extension keeps is
refused by name: `--name` (the label), `--psml-lib` (the
pseudopotentials), `--structure`, `--vacuum` and `--stage-strategy` (the
junction and its stages); an `--engine` other than the finished
calculation's, as below; `--slot junction=` names a frame set of the same
junction or is refused by name
(*A frame set of the same junction*, below). **A finished calculation whose
template its reader refuses is refused, in the reader's words, before
anything is written** (`reuse.reused`, the one door `--reuses`, the
Transport tab's pick and its Describe open the finished calculation
through); one described before 2.101.0 is read by key
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b), and the new
template is written current from it. You then change what the new
question asks, on the Transport tab before Describe or on Task setup after,
as for any calculation. The describe copies no run.

- **The label is the finished calculation's**: SIESTA's `SystemLabel` names
  every file a deck reads and writes, and is engine input — decks under two
  labels are never the same calculation ([`engines/transport.md`](?doc=engines/transport.md) § 6.1).
- **The engine is the finished calculation's** *(the user, 2026-11-02)*: a
  run on another engine runs another calculation, and nothing the finished
  one computed would be taken ([`engines/transport.md`](?doc=engines/transport.md) § 6.1). `--engine` beside `--reuses` may be
  left out; another engine than the finished calculation's is refused,
  naming both — on the Transport tab's Describe, the engine strip's.
- **A USER-CUSTOM zone is not carried**: the zone [`engines/transport.md`](?doc=engines/transport.md) § 6.1's comparison merges is
  the one in the deck this calculation's prep wrote, so a keyword typed into
  the finished calculation's deck makes its stage run here, the keyword named
  as the difference.
- **The junction's citation is read as for any calculation** ([`engines/transport.md`](?doc=engines/transport.md) § 1.1, *The
  first prep*): the record travels, and a cited pair edited since is refused
  by name.

**A finished calculation whose record of its junction is not there whole** —
its `slot-provenance.json` or its composed junction missing or incomplete —
is described all the same, saying so: its first prep composes the junction
again from its citation, and nothing the finished calculation computed is
then reused — every stage runs here. One whose composition record is of
another format, or whose junction a later molbuilder wrote, is refused in
its reader's words ([`engines/transport.md`](?doc=engines/transport.md) § 1.1). (Citing a frame set needs that record: it is
compared with it, and refused without it.) **The refusals are asked twice**,
at describe and again at that first prep, by the one answer
(`reuse.finished_junction`): a cited pair edited since the finished
calculation was composed from it, and a frame set whose first frame is not
the finished junction — the finished calculation may change between the two.

Refused, before anything is written: a folder `--reuses` names that is not a
transport calculation's — said in its description's own words; another
engine (*The engine is the finished calculation's*, above); a new folder
inside the finished calculation ([`engines/transport.md`](?doc=engines/transport.md) § 3.1, *A calculation's folder is its own*;
`describe.refuse_described`); a new folder that holds a description, as
every describe refuses.

## 4. Extending it — what may change, and what is fixed *(the user, 2026-10-22, 2026-10-23)*

*(The user, 2026-10-22: "why can't we just have the citation be limited to a
few parameters that we actually allow them to change or suggest they would
change? … what are the things that we could touch and what are the things
that we should not touch?"; the four answers the same day: the fixed values
read-only with a way out; voltages and treatment, the energy window and its
finer grid, the transmission's analysis and the device's convergence
offered; the same limits on Task setup; the command line saying what will be
reused, never refusing.)*

**An extension keeps what the finished calculation computed once for every
voltage, and changes only what is computed per voltage.** The ladder says
which is which (`stages.per_point_rungs`): the **seed** and the **leads** run
once, their results — the leads' Hamiltonians, the seed's density — the
bias-independent ground every point stands on ([`engines/transport.md`](?doc=engines/transport.md) § 1.2); the **device** and the
**transmission** run per point. So:

| what | in an extension | what a change re-runs (§ 10; per stage: [`engines/transport.md`](?doc=engines/transport.md) § 1.2) |
|---|---|---|
| **the voltages** — added or removed | **yours** | each new voltage's device and transmission points; nothing under the low-bias approximation while the window reaches it, nor for a voltage removed (*A narrower question*) |
| **the treatment** — low-bias ↔ self-consistent | **yours** | to self-consistent: the device and the transmission at every voltage but 0 V, whose points are taken over; to the low-bias approximation: nothing |
| **the energy window** and how many times finer | **yours** | the transmission at the new energies only — the finished ones shared exactly |
| **the transmission's tab** — its k-point grid, broadenings, eigenchannels, the DOS it writes | **yours** | the whole transmission, every point |
| **the device's tab** — its NEGF contour, its mixing, its tolerances, its iteration budget | **yours** | every device point, and the transmission on it |
| **the shared panel** — basis, functional, mesh, temperature, spin, the shared k-point grid | **fixed** | everything |
| **the seed's and the leads' tabs** — `electrode_kz` among them | **fixed** | everything |
| **the junction**, its rename, its label, its pseudopotentials | **fixed** — but a frame set whose frame 0 is that junction may be cited in its place (*A frame set of the same junction*, below) | — another junction is another calculation |

**Fixed is shown, read-only, with its way out** — what an extension is not
for is never edited inside one:

- **Shown, read-only**: every fixed value stays in view as the finished
  calculation states it — the schema served with `reuses` marks the shared
  panel's and the seed's and leads' fields *locked*, each *the value
  &lt;name&gt; ran with* (`transport.reuse.Extension`, the one rule, its value
  the one the finished calculation ran with), and the page lists them,
  folded, under *Fixed by &lt;name&gt;* (*On the page*).
- **One action starts a new calculation**: *Start a new calculation from
  &lt;name&gt;'s junction with these settings* (the frame set's citation in its
  place when a set is cited) cites the junction again as a new calculation
  that reuses nothing, its cards starting from the values chosen in the
  finished one — each stage's own, and each shared value its template says
  is the person's (the lock's `chosen`), among them what its citation asks
  of the person, drawn as the citation's own panel draws it (a pair's
  pseudopotential directory, `asked_of_the_person`); a value cited from the
  junction is cited again, and a value nobody chose — a default, or a cited
  value the person emptied — stays not chosen, blank (the lock's `blank`).

**The Transport tab's Describe holds the limits**:
the fixed stages keep the finished calculation's own values, and a changed
fixed value, its rename or its label changed is refused by name, nothing
written
(`transport.reuse.Extension.refusal`).
The junction is the finished one or a frame set whose first frame is it:
Describe refuses any other, nothing written (`transport.reuse.write_reusing`,
*A frame set of the same junction*, below), and Task setup's Save refuses any
change of junction, because a calculation's id is built from its name and
its junction. Each change at Describe is measured against the finished
calculation's description it is made from. Once described, an extension is a
calculation like any: a stage copied in that its description then gives
otherwise is written and said, as any stage that has run
([`web/task-setup.md`](?doc=web/task-setup.md) § 8).
**Task setup keeps the same limits** ([`web/task-setup.md`](?doc=web/task-setup.md)
§ 3): the seed's and the leads' rows and the shared values read-only, *fixed
by* the finished calculation, and a group copied in saying in its tab where
each run came from, above its run card — what it is launched again with.
**Every change of yours says what it re-runs** — the row above, in the
sentence its control says (`transport.reuse.Extension.says`, drawn as it
is; the one door every surface draws the limits from and Describe checks
them by) — what the finished calculation *computed*, its voltages and its
treatment, read from what ran (`Extension.computed`, `record.treatment_run`:
its points as prep wrote them), never its description since
([`execution/job-system.md`](?doc=execution/job-system.md), *Changed after it ran*).

**What the extension will reuse is one answer** (`reuse.decide`, the rule
above): said once it is described — on the Transport tab beside Describe's
answer, by `molbuilder describe --reuses`, on Task setup's Preview and by
`prep task` — every group copied in, every point taken over, every point's
energies shared, and what runs here, each in the manifest's words. The
command line limits no value: a fixed value typed into the template is the
person's, and the manifest names what it makes run again.

## 5. A frame set of the same junction *(the user, 2026-10-24: "yes to R6", "go ahead, contract first")*

A frame set is the junction at several geometries, in one pair ([`engines/transport.md`](?doc=engines/transport.md) § 2a.9);
what made them is its maker's. Its first frame is often exactly the junction a
finished calculation already ran — on AuBDTAu, a set displaced along one
vibrational mode began at the junction its finished single-bias calculation
at 0 V ran. The seed, both leads and the first frame's
device and transmission are then calculations the finished one already made,
hours each on a cluster. **So an extension may use a frame set in place of
the finished junction, when the set's first frame is that junction.**
Without a set, it uses the finished junction as it ran.

**"Is that junction" is checked when the extension is described**, against
the junction the finished calculation ran as its folder recorded it, by the
one comparison two junctions are compared by (`compose.junction_difference`),
both in the order the person listed the atoms. Anything else is refused,
naming the atom or label that differs, and nothing is written
(`transport.reuse.frame_set_refusal`). A finished calculation whose record
of its junction cannot be read is refused too, in that reader's words.

| must be the same | why |
|---|---|
| the atoms, the same count and elements, in the same order | every input file lists them in that order |
| each atom of the first frame within `structure.SAME_PLACE_ANG` (10⁻⁶ Å) of where the finished junction has it | the finished results were computed at those positions |
| the cell, and whether x and y are each periodic or isolated (z is the transport axis in both) ([`engines/transport.md`](?doc=engines/transport.md) § 6.1c) | the leads repeat along the cell (invariant I6, [`engines/transport.md`](?doc=engines/transport.md) § 5); the vacuum and the k-point grid of every stage follow these |
| the atoms labelled `L-electrode`, `R-electrode`, `bridge` and `buffer` (`sort.PARTITION_LABELS`) | they decide the leads, the device's regions and the order the engine reads the atoms in ([`engines/transport.md`](?doc=engines/transport.md) § 4) |

**What may differ: which atoms are held fixed, and any other label.** A
vibration usually holds much more of the junction than transport needs —
everything but the molecule in the gap and a few surface metal atoms
([`engines/vibration.md`](?doc=engines/vibration.md) § 2.3a). Transport asks one thing of the held atoms:
that every electrode atom is among them ([`engines/transport.md`](?doc=engines/transport.md) § 1.1, Step 0, *What transport
asks of the held set*). No transport input file states which atoms are
held — the stages solve the electrons with every atom where it is, with no
`Geometry.Constraints` — and the atom order the engine reads follows the four
labels above (the pair's `atom_order`, `kind_table.atom_order`), never the held atoms. So a larger held
set changes nothing the engine reads. *(Measured on AuBDTAu, 2026-10-24: the
finished junction held its 150 electrode atoms, the mode's frame set 292, the
electrodes and 142 more gold atoms; the seed's, both leads' and the first
frame's device input files built from the set are the same, as SIESTA reads
them, as the ones the finished runs ran, `engine_input_differences`.)* The
set's other labels — `VIB_CALC`, any of the person's — travel with it and
nothing here reads them.

**What the extension keeps, and what it takes from the set.** Like every
extension, it keeps the finished calculation's name (its label), its
parameter template, its run cards and its pseudopotentials. The junction is
the set's, every frame, recorded in the new folder by its first prep
(`compose.write_compose_record`), so the device and the transmission run
once per frame and voltage ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11).

**What is reused follows the rule above**, one input file at a time —
nothing new decides it. The seed and the leads are copied when their input
files, built from the set's first frame, are the same as the ones the
finished runs ran. A device or transmission result is reused for the first
frame where the finished calculation holds the same voltage, computed the
same way from the same inputs; a calculation of one geometry holds its
results at the first frame (`point_key`), so **only the first frame** can be
reused, and every other frame is computed. The other way round — a finished
calculation that ran a frame set, extended with one geometry — is a narrower
question: the first frame's device and transmission results are copied in,
and nothing runs (*A narrower question*, below). A transmission whose energies
differ is computed too, sharing only the energies that are exactly the same
(§ 8). *(Measured on AuBDTAu, 2026-10-24, a scratch copy, nothing
launched: the seed and both leads copied, the first frame's device and
transmission reused — about 7 h, 6 h and 45 h on Sol — and frames 1 to 4
computed. Its device ran twice, the second run continuing the first, so the
second run's own record lists only the leads as its inputs; following the
continuation back to the first run adds the seed's density, and that is what
the new device's inputs are compared with — *At prep*, below.)*

**Where it is asked**, both through the writer every extension is described
by (`transport.reuse.write_reusing`), which checks the set
(`transport.reuse.frame_set_of`) — and again at the first prep, which takes
the set and writes it here (*Describing it*, above):

- **The command line**: `molbuilder describe --reuses <finished> --slot
  junction=<the set's .xyz>`. Its answer says the junction is the set's,
  how many frames it has, and that its first frame is the first frame the
  finished calculation ran.
- **The Transport tab**: the extension's junction is a choice of two —
  the one the finished calculation ran, with its number of frames, or *a
  frame set of it*, whose *Choose a frame set…* opens the picker. The picker checks
  each citation you select — a frame set's `.xyz`, or any other whose first
  frame is that junction, the folder of an optimization's run among them — and
  shows the answer before you confirm (`describe_attempt` with `reuses`): one
  whose first frame is the finished junction reads *its first frame is the
  junction &lt;name&gt; ran*, followed by what it is; one whose first frame is another
  junction, or that does not compose, shows why it is refused, and the
  junction you had stays. Once a set is cited, the panel names it, says the
  device and the transmission run once per frame and that the plan
  Describe shows says which results are reused, and the viewer and the
  frame card show it; choosing &lt;name&gt;'s junction goes back, and choosing
  the frame set again brings back the one last cited; reloading the page
  keeps the set. *Start a new calculation from &lt;name&gt;'s junction with
  these settings* (the frame set's citation in its place when a set is
  cited) starts from the junction shown — the finished one, or the set
  cited. **Not citing a set is describing with the finished junction**, as
  the finished calculation ran it.

Once described, the set is the calculation's junction: its run id is made
from its name and this citation ([`execution/run-identity.md`](?doc=execution/run-identity.md) § 2), so saving another
junction on Task setup is a different calculation and is refused.

## 6. At prep — a group copied in, or prepared here

Prep asks of each group it is to prepare, before it plans it, in the ladder's
order — so a group's upstream is answered first, in this prep or an earlier
one:

| each member's newest run in the finished calculation | the group |
|---|---|
| holds every result this calculation describes, each done — a stage of points: every point it describes, more being left behind; a stage run once here, from points there: its point at the first frame and 0 V — the same calculation as the deck rendered now; every stage it takes inputs from copied in | **copied in**, when every member's is |
| another calculation, a result it does not hold, an input from a stage this calculation does not copy in — each difference named; not finished, a result not done, not there — its state named | **prepared here**, as in any calculation |

The run asked is the **newest**, as every hand-over asks ([`execution/job-system.md`](?doc=execution/job-system.md),
*What a stage takes, and when*). A folder `reuses` names that is not there answers every
group *prepared here*, saying so.

**A group copied in** has its stages' files prepared as any stage's — the
decks rendered now, which are the decks the finished runs ran — and **every
run of each member copied, under its own name**: `run-0` and `run-1` as they
were, so every record inside them — what each run continued from, what each
gathered, its launch record's — names a run that is here, the stages it
gathered from being copied in too. The runs are copied as they are, their
stamps among them, **but the engine's scratch** (`warmfiles.is_scratch`: the
leads' surface Green's functions) and with each launch record copied last, so
a copy cut short reads as a run never launched; beside each, **`.copied-from`**
names the run it is a copy of, tree-relative as `reuses` is — a run the
finished calculation copied in itself names the run its own `.copied-from`
names, one hop. A run of the stage prepared here and never launched is
removed first. The launch folder that sent the finished runs — its walk
scripts and their logs — stays in the finished calculation.

**When the newest run holds more results than this calculation describes**,
in the same folders — fewer voltages — every run is still copied whole, and
a result this calculation does not describe stays in its copy, unread: every
reader finds a run's results by the description. **When this calculation
keeps them in other folders** — one geometry where the finished calculation
ran a frame set, or a stage run once here where it ran points — only the
newest run's results this calculation describes are copied, as `run-0`, each
where this calculation keeps it (a point's folder, or the run's own folder
for a stage run once), its folder stamped as this calculation's — a run of
points a container, a result a run. Each carries its own `.copied-from`,
naming the result it is a copy of, and its records of what it was given and
what it continued from, **each folder they name moved to where this
calculation keeps it** — the seed's and the leads' runs, copied whole, keep
their names — so a launch again takes the inputs the result was computed
from, and a calculation that later reuses this one compares them; a result
it continued from that this calculation does not hold is not named. A run of
points brings its own files too — its index, and its record of what its
gather gave its points; its scratch folder (`tsgf/`) is made, empty, the engine's files
left behind; the results this calculation does not describe are left
behind, and the manifest names them. The newest run's launch record is
copied last, its `continued_from` the one record of what the run continued
from — moved as the others, or `null` where this calculation does not hold it. *(The
user, 2026-10-25: "when citing a multi frame calculation, first frame result
is used ... same checking for validate if this reuse is correct should still
be in place"; "One rule: reuse completes".)* The first frame of a frame set is its
reference, the relaxed geometry for every set the motion toolkit writes
([`model/structure.md`](?doc=model/structure.md) § 2.2f).

**A run copied in is a launched run of this calculation**, its launch record
the one it was launched with: `status`, the gather, the ladder, the record and
the Results tab read it as any finished run, saying *copied in from* the run its
`.copied-from` names (`runrecord.copied_in_said`) — of the run and its stage, never
of its points. Its group is launched, and the next step is the first
group not finished ([`execution/job-system.md`](?doc=execution/job-system.md), *The next step*) — with every group copied
in, `summarize task`. A group copied in is in no sequence of groups
(`--one-job`): no job launches it. Changing what a member computes is then
what it is for any launched stage ([`execution/job-system.md`](?doc=execution/job-system.md), *How the checkpoint
supports you*); its way back is the state saved before the prep that copied it
in, whose note says so — `… · before prep task group 1 (seed, electrode_L,
electrode_R), copied in from lowbias_local`.

**A group prepared here** is prepared as in any calculation, and **a stage of
points in it takes points over from the finished calculation at its first
launch**, as a warm launch takes over its own done points ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11): each
point the finished calculation's newest run of the stage holds done, that ran
the same calculation as this stage's deck at that point, and whose inputs this
calculation copied in or took over from the same finished point — a
transmission point's device point, taken over by this calculation's device
run from the point that point gathered — is copied into the point's folder.
A point's inputs are what its run carries: its own record and, for an input
a warm launch kept from the run before it, what that run gathered, one hop at
a time through `run.json`'s `continued_from` — the one answer a launch again takes its
inputs by (`runrecord.carried_gather`, [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4) — so a device
launched twice, the second warm, carries the seed's density its first launch
gathered. What is copied:
the engine's files and the run's own account (its output, its ending, its
monitor's records), but never its records of runs (`.continued-from`,
`.gathered-from`), its folder's stamp or a launch record. Its records are this
run's — what the gather gave the point, as for a point walked — and the run's
index names the point it was taken over from (`taken_from`), the one record, as for a
point a warm launch takes over: one copier (`materialize.take_over`). The rest are walked, a new
voltage starting from the closest voltage before it in its frame that ran, a
point taken over among them ([`engines/transport.md`](?doc=engines/transport.md) § 1.1, step 4). A point is a frame and a voltage,
matched as such; a stage the finished calculation ran once is its 0 V point on
its first frame — so a calculation that leaves the low-bias approximation takes over
the 0 V device and transmission points the finished one computed.

**A narrower question** — fewer voltages, or one geometry where the
finished calculation ran a frame set (its first frame is used) — is answered
from the finished results: every stage that holds them is copied in at
prep, and nothing of it runs. The manifest names what the copy holds that
this calculation does not ask — a voltage removed, copied with its run and
never read; a frame left behind. A stage copied in is computed here only
when you launch it again.

## 7. The manifest — what is copied, and what runs with the new request, before anything is written *(the user, 2026-10-22: "the user get a manifest of what will be copied over to continue as a new task with the new parameter request")*

**One answer, composed once by prep's question and shown wherever a prep is
asked about, before it writes**: for each group in the ladder's order, copied
in — each run, where it comes from, how it ended and its size, and what of it
is left behind — or prepared here, with what decided it: each difference of
the new request as it reaches that stage, in the words of [`engines/transport.md`](?doc=engines/transport.md) § 6.1's comparison,
or the finished run's state — a change of shape, a stage run once against a
stage of points, said by what each calculation runs. A run copied in names
the results it holds that this calculation does not describe: copied and
unread, or left behind. **A result short of done is warned of**: for each stage, when the
finished calculation's newest run of it has ended holding a result short of
done — asked or not, copied in or prepared here — the manifest says, under the
group, `warning:` that run, each such result and how it ended in the done
door's words — *not finished*, *finished, not converged (SCF NO)* (possible only
where the run's `scf_must_converge` was false; SIESTA otherwise stops it), a
file missing — and that such a result can mean a problem in the physics or in
the parameter choices. It decides nothing: a stage run once is copied when its
run's completeness is *complete*
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2), as this calculation's own gather would take it, and the results that finished are reused all the
same *(the user, 2026-10-25)*. For a stage of points
prepared here, the points its first launch will take over, from which run,
and the points it will walk, and why each point the finished calculation
holds is walked: its newest run never launched, the point not done there —
in the done door's words — another calculation, or other inputs.
Then the totals: what is copied now, what the transmission's first launch
will copy into its points' `shared/`, and what the next save stores again.

```text
reuses AuBDTAu/transport/lowbias_local -- what this calculation copies, and what it runs
  group 1  seed, electrode_L, electrode_R  copied in
           01_seed/run-0         <-  lowbias_local/01_seed/run-0         finished  409.6 MB
           02_electrode_L/run-0  <-  lowbias_local/02_electrode_L/run-0  finished  102.4 MB
           03_electrode_R/run-0  <-  lowbias_local/03_electrode_R/run-0  finished  102.4 MB
  group 2  device                          copied in
           04_device/run-0       <-  lowbias_local/04_device/run-0       finished  2.6 GB  (tsgf/ left behind)
  group 3  transmission                    prepared here -- transmission: lowbias_local/05_transmission/run-0 ran another calculation -- block TBT.Contour.window, row 2: the run had from -2.0 eV to 2.0 eV, it renders from -2.997506234413965 eV to 2.997506234413965 eV now; block TBT.Contour.window, row 3: the run had points 401, it renders points 601 now
           its energies:
             0 V    shares 401 of 601 energies with lowbias_local/05_transmission/run-0 -- computes 200 here
  copied now: 3.2 GB -- the transmission's first launch copies 819.2 MB into its points' shared/ -- the next save stores it again: 4.0 GB
```

- **On the terminal**, bare `prep task` lists it with the groups it offers, so
  picking a group is agreeing to its copy; a prep that names its groups
  (`--group N`) prints it with its answer.
- **On Task setup**, the Preview shows it before Prep is pressed, and Prep
  writes the plan the Preview showed ([`execution/job-system.md`](?doc=execution/job-system.md),
  *Every refusal, and its way on*, R-P14: a Prep whose plan differs from the
  one previewed).
- **Kept**: in the plan the folder holds in reading order (`STAGE-PLAN.md`,
  under its table, where what each stage's first launch takes is said), and
  in the ledger (`jobset-decisions.log`), a line for each copy; the first
  launch's `launched` line names each point taken over.

The take-over is the first launch's, and its launch shows its points and
asks once, as every launch does ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0) — taken from the
newest run it finds, which it says.

## 8. A transmission point's energies — each computed once, shared only when exactly the same *(the user, 2026-10-22)*

*(The user, 2026-10-22: "we should not do tricks about saving points, rather,
it is an honest parameter reset - user could change window size, range, and
point density, the only thing that is shared is the energy/density of
states/device matrics (or anything else that could be shared)"; then, shown
what a transmission point costs: "can we offer the option of detecting which
points can be exactly shared and which ones must be recalculated?"; and "i
agree with your recommendation" — strict sameness, nothing approximated.)*

**The window is the person's, whole**: its range, its size and its point
density are the transmission's own parameters, set as for any calculation,
and a point's result is that grid — every energy of it. **What is shared is
what is the same**: the seed's density, the leads' Hamiltonians, the device's
converged density and energy-density matrices and its Hamiltonian, copied in
with their runs — and, within a transmission point, **every energy the
finished point computed exactly**. A transmission point costs its energies
times its k-points, each energy independent of every other ([`engines/transport.md`](?doc=engines/transport.md) § 1.2); an energy
computed once is not computed again where a point adds energies to it.
**A transmission that runs once** — under the low-bias approximation, or at a
single bias — is its one point, the run itself ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11), and shares as any
point does, its `shared/` in its run's folder (the manifest's example above).

**When a point shares energies** — all of these, at prep:

- the finished calculation's newest transmission run holds the point — the
  same frame and voltage — done;
- this stage's deck at that point is the same calculation as the finished
  point's **but for its energies**: rendered with the finished point's
  contour in place of its own, it is the same engine input ([`engines/transport.md`](?doc=engines/transport.md) § 6.1's door,
  asked unchanged);
- its inputs are the finished point's: its device point copied in with the
  device's runs, or taken over by this calculation's device run from the
  point the finished point gathered; its leads copied in;
- **the two grids hold energies in common, and the new one adds at least
  one** — an energy in common is the same energy to floating-point precision,
  within 10⁻⁹ eV, the finished point's read through the one door that reads a
  point's energies (below, *The point's result is its grid, joined*), from its `.TBT.nc` files, which keep them at full
  precision, never the five decimals its `.TBT.AVTRANS` prints; never a nearby
  one. Every energy in common is shared and the rest are computed here — a
  window widened, shifted or cut finer. A grid whose every energy the finished
  point holds, and that holds fewer, asks a narrower question: it runs whole,
  and the manifest says how many energies it computes again — no run is made
  with nothing to compute.

**A point whose grid is the finished point's own** — every energy the
finished point holds, its own and those it shared, and no other — **is that
point**: it renders the finished point's contours, so it is the same
calculation, and it is copied in with its run or taken over, its `shared/`
with it. Only a finished point that is done holds its energies: one that did
not finish, or lacks its `shared/` and its record, is no point to be, and a
transmission that ran once is its one point, judged so
(`continuation.done`, `reuse.that_point`).

**Exactly the same, and nothing else**: an energy is shared when the finished
point computed that energy — never one a few 10⁻⁶ eV away: the transmission's
narrowest features are as wide as its broadening, 10⁻⁴ eV at the catalogue's
defaults (`tbt_elecs_eta_ev` 10⁻³ eV, the device's contour η a tenth of the
smallest electrode's, [`engines/transport.md`](?doc=engines/transport.md) § 2a.13). Two mid-rule grids hold energies in
common when, for instance, one's spacing is the other's, or the other's over an
odd number, and its ends lie a whole number of its spacings from the other's —
the energies themselves are compared, so any grid that holds some is found — −2…2 eV at
401 points, extended by 100 spacings a side, is −2.997506234413965…
2.997506234413965 eV at 601; cut three to an interval, 1203. **Every
transmission deck writes its window's ends at full precision** — tbtrans
computes its energies from them, and an end rounded to five decimals is
another energy; [`engines/transport.md`](?doc=engines/transport.md) § 6.1 reads a value as a number, so `-2.00000` and `-2.0` are
the same input. The energies of two runs agree to rounding (10⁻¹⁵ eV), and
the 10⁻⁹ eV holds while SIESTA and sisl convert Ry and eV by the same
CODATA factors; a build that does not shares nothing, which is safe.

**A wider window, fitted to the finished grid** *(the user, 2026-10-22:
"can't we use "old point gap" and target window to automatically generate
that list? … we are working on the "expanding" design")*. In a calculation
that reuses a finished one, **you state the window you want — its range, and,
to go finer, how many times finer, an odd number so every finished energy
stays a point — and molbuilder fits the grid to the finished point's**: its
spacing, over that factor, and its alignment, extended outward by whole
spacings until the range you asked is covered. Every finished energy is then
a point of the new grid and every new energy lies at the same spacing, so the
transmission computes the new energies alone. One door fits it
(`transport.window.fitted`: the finished grid, the range asked, the factor →
the window's ends and its point count), and what it answers is **the
transmission's own values** — where the page's *use these* writes them too,
so the window has one home on both roads — said where it is fitted, with the
range asked:

```text
transmission window: -3…3 eV asked, fitted to the finished grid -- -3.00748…3.00748 eV at 603 points, 0.00997506 eV apart, every one of its 401 energies kept
```

- **Where it is asked**: `molbuilder describe --reuses <finished> --window
  -3,3 [--finer 3]`; and on the Transport tab and Task setup, the
  transmission window of a calculation that reuses one offers the fit beside
  its fields — the range asked, the fitted ends and count, and *use these*,
  which writes them as the transmission's own values: into its tab on the
  Transport tab, on its row on Task setup. A window typed value by value
  stays as typed and shares what it shares; nothing is fitted unasked.
- **With the catalogue's default** — −2.005…2.005 eV at 401 points, the
  energies on the 0.01 eV lattice, E_F among them (the user, 2026-10-22: *"i
  would agree to your recommendation of default numbers for starting"*) — a
  window fitted to −3…3 eV is −3.005…3.005 eV at 601 points.
- **The finished grid is its point's window as its deck states it** — its
  ends and its count, the numbers tbtrans computed its energies from; a point
  that shared energies, the grid its record describes — at the finished
  calculation's newest transmission run's first point done
  (`transport.reuse.finished_window`). A range whose ends the finished energies
  already reach — the first at or below it, the last at or above — fits that
  window end for end: the same deck, copied in.

**What the point's run computes**: the energies its grid holds that the
finished point does not — **written in its deck as line contours**, each a
run of those energies at one spacing (`part line`, `from … to …` at full
precision, `points`, `method mid-rule`), every one named in the deck's
`TBT.Contours` list: tbtrans computes them all, saying *Contours are not
connected* when they do not join (`m_tbt_contour.F90`). A window widened or
shifted adds at most two, one each side; a grid cut $n$ to an interval ($n$ odd),
$n - 1$ between the old energies. So [`engines/transport.md`](?doc=engines/transport.md) § 6.1's door, which reads deck text, sees
every energy the point computes. A comment of the deck's — molbuilder's,
which the engine does not read — names the finished point the contours
complement and how many energies it holds. Prep writes it with the deck; a
launched point prepared again for its job request keeps its contours, read
back from the deck prep wrote for it, never decided again.

**One moment, one record**: prep decides — the manifest says it — and the
point's deck records it. The transmission's first launch copies the finished
point's energies into the run's point folder, from the point the deck
names. **Every launch that walks a
sharing point gives it its energies**: a launch again, warm or cold, copies
them from the stage's newest run that holds them whole — its `shared/`, with
its `.copied-from` — or, with none, from the point the deck names; a point
taken over carries its `shared/` with it.

**Where the shared energies lie**: a folder of the point's own, **`shared/`**,
its name the layout's (`paths`) and its stamp the role `shared`
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.4a) — a folder
because tbtrans refuses to start where its own `<label>.TBT.nc` lies
(`m_tbt_save.F90`) and overwrites its text outputs. It holds what the readers
read of the finished point — its `.TBT.nc`, the digest of it, and its
k-averaged text files (`.TBT.AVTRANS_<pair>`, `.AVTEIG_<pair>`, `.AVDOS`,
`.AVADOS_<lead>`, `.AVBDOS_<lead>`; `.TBT_UP.` and `.TBT_DN.` on a polarized
point; [`model/parse.md`](?doc=model/parse.md) § 5e), and its own `shared/`
when it shared energies itself — and **`.copied-from`, written last**, naming
the point it is a copy of: a folder without it is a copy cut short. A
point that shares energies is done when its own run is, and its `shared/`
holds that record (`continuation.done`, asked with what the point must hold,
`transport.stages.must_hold`).

**The point's result is its grid, joined** — by one door that reads a
point's energies and every value on them, from its own run and its `shared/`,
recursively, in the grid's order: T(E) and each spin's, the DOS and its
regions, the leads' DOS, the eigenchannels, a selection's PDOS — asked by the
record, the data file, `/api/transport/pdos` and the Results report alike, and
by the sharing test itself. Every point of the calculation therefore lies on
the grid described. **A joined point's current is the record's**, by tbtrans's
own rule — each energy's transmission, times its weight on the grid, times the
two leads' Fermi functions' difference (`m_tbt_save.F90`) — since tbtrans's
printed current covers its own run's energies alone; the record and the data
file say, point by point, which current each is (`current_from`: `tbtrans`, or
`joined`), and a joined point's printed current is not one (the data file's
fill value). Under the low-bias approximation the record integrates T(E, 0)
as it does for any point ([`engines/transport.md`](?doc=engines/transport.md) § 2a.10), over the joined curve. **What a run
computed is its own**: TBtrans's account of a point's loop counts the
energies its run computed — *200* — and the record says beside it what the
point shares, from its deck's record (`shared`: the finished point, the
energies it holds, those computed here — *401* and *200*), so the loop
measured is that run's.

**The manifest says it, point by point**:

```text
           its energies:
             0 V    shares 401 of 601 energies with lowbias_local/05_transmission/run-0 -- computes 200 here
```

and a grid typed value by value that keeps fewer than every finished energy
— none, or a few — is said so, with the window fitted to the range it asks
beside it, the person's to take or leave *(the user, 2026-10-22: the fit
offered beside any partial share)*:

```text
             0 V    shares none -- -3…3 eV at 600 points holds none of lowbias_local/05_transmission/run-0's 401; fitted to the finished grid: -3.00748…3.00748 eV at 603 points, holding all 401
```

A grid typed value by value that holds one energy in common — −3…3 eV at
601 points against −2…2 eV at 401, both holding $E = 0$ — shares that one, and
the manifest says it, the fit beside it and the size its first launch copies
in the totals:

```text
             0 V    shares 1 of 601 energies with lowbias_local/05_transmission/run-0 -- computes 600 here; fitted to the finished grid: -3.00748…3.00748 eV at 603 points, holding all 401
```

## 9. What is never copied

- **The leads' surface Green's functions** (`tsgf/`): one bias, one run
  ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11) — a device point that runs here computes its own; the folder is
  made, empty.
- **A result that did not finish, or a run still going**: a stage is copied
  only when its newest run has ended and every result this calculation asks
  of it finished there; otherwise it is prepared here, and the results that
  did finish are taken over one by one (*At prep*) — to reuse the rest, let
  them finish in the finished calculation and prepare again. A stage copied
  in the same folders carries all its runs, the older ones too, because the
  newest continues from them (`run.json`'s `continued_from`); re-laid, the newest run's
  asked results alone.
- **The launch folder** that sent the finished runs: their walk scripts and
  logs stay where they ran.

## 10. What it gives, and what it costs

| the new question | copied in at prep | taken over at a first launch | runs here |
|---|---|---|---|
| the window changed — its range, its size, its point density | the seed, both leads, the device | — | at every transmission point, the energies the finished point did not compute; shared, those it did, exactly — when the two grids hold energies in common; a grid that holds none, or lies wholly inside the finished one, runs whole |
| another transmission k-point grid, broadening or output | the seed, both leads, the device | — | the transmission, every point, every energy |
| the device's tab — its NEGF contour, mixing, tolerances, iteration budget | the seed, both leads | — | every device point, and the transmission on it |
| more voltages, self-consistent | the seed, both leads | the device's and the transmission's points already converged | each new voltage's device and transmission points |
| more voltages, the low-bias approximation — while the window reaches $\pm(\lvert V\rvert/2 + 5\,kT)$ of each ([`engines/transport.md`](?doc=engines/transport.md) § 1.2) | every stage: the bias list reaches no deck ([`engines/transport.md`](?doc=engines/transport.md) § 2a.10) | — | nothing: `summarize task` computes the new voltages' currents from T(E, 0) |
| the low-bias approximation left for the self-consistent treatment | the seed, both leads | the 0 V device and transmission points | every other voltage's device and transmission points |
| the self-consistent treatment left for the low-bias approximation | every stage: the device's and the transmission's 0 V results on the first frame, as the run that runs once here | — | nothing |
| fewer voltages, or one geometry where the finished calculation ran a frame set | every stage: the results asked | — | nothing |
| `electrode_kz`, or a value every stage shares | — | — | every stage |

**The new calculation is whole**: its saved states, its download and its
record hold everything it computed and copied, and the finished calculation
can be moved or removed once every stage prepared here that reads it has had
its first launch — a stage of points that takes points over, and a
transmission whose points share energies. **The copies are the price, and twice**: a device point's folder
holds its `.TSDE`, its `.TS.HSX` and its own copies of the leads' `.TSHS` and
the seed's density, a transmission point's its `.TBT.nc`, whose densities of
states are kept for each k-point — about 0.2–0.3 GB and 0.6–0.9 GB a point on
a junction of some 3000 orbitals, an estimate, not a measurement — and the next
save of the folder's state stores what was copied again, by content
([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 9), so a reused GB is two in the new folder. Prep says
the size of what it copies.

## 11. On the page

- **The Transport tab** — the junction card's picker takes, beside a finished
  optimization's run and a structure pair, **a transport calculation's folder**.
  The describe door answers its meta line — *a transport calculation ·
  lowbias_local · its junction, cited from …/run-2 · low-bias-approximation ·
  0 V, 0.2 V · −2…2 eV at 401 points · every group finished* — its
  treatment and voltages as its runs computed them (`Extension.computed`),
  its window the one its newest transmission run computed, as its deck
  states it (`reuse.finished_window`; before any point of it is done, the
  window it is described with) — and the page draws an extension, with its limits
  (*Extending it*): the bias list and the treatment from its description,
  the device's and the transmission's tabs from its stages' overrides, each
  saying what a change re-runs; the shared panel, the charge-and-spin card
  and the seed's and the leads' tabs not drawn, their values listed under
  *Fixed by &lt;name&gt;*; the rename is its own and is not offered. **Describe**
  writes what `molbuilder describe --reuses` writes, through the same
  writer ([`web/web-api.md`](?doc=web/web-api.md) § 5d.2, `POST
  /api/transport/describe`); the describe door serves the limits whole in its
  field `extend` (`Extension.to_wire`: the stages kept, what each control
  says, the stage a fitted window is written into).
  **An extension has its own layout** *(the user, 2026-10-25: "when you
  decide to extend a calculation, a lot of the parameters should no longer
  be changed, only a handful of things can be further changed, this is not
  clear in the UI design"; "build the layout, live plan before describe")*.
  Picking a finished calculation's folder turns the page into five parts,
  in this order:

  1. **What you are doing** — *EXTENDING &lt;name&gt;*, with what it describes:
     its voltages, its frames, its energy window. One sentence says the
     rest: its finished results are copied where nothing changed — the
     plan below names each — only what you change is computed, and &lt;name&gt;
     is never modified. The card's prose about citing is not shown. The way out — *Start a new
     calculation from &lt;name&gt;'s junction with these settings* — sits on its own
     row, styled apart from the actions that stay, and names what it starts
     from: &lt;name&gt;'s junction, or the frame set cited.
  2. **The junction** — two choices: &lt;name&gt;'s junction as it ran, its frames
     counted, or a frame set of it (*A frame set of the same junction*); the
     choice held is the one Describe writes.
  3. **What you can change** — the voltages (add or remove), the treatment,
     the energy window and its finer grid, and the device's and the
     transmission's settings — those two stages' tabs alone — each saying
     what a change re-runs.
  4. **Fixed by &lt;name&gt;** — folded, view only: the shared values and the
     seed's and the leads' values, each as &lt;name&gt; ran it, and nothing of
     them is sent at Describe. Changing one is a new calculation: the way out
     above.
  5. **The plan, then Describe** — the plan of what is copied from &lt;name&gt;
     and what is computed, worked out again whenever anything above
     changes, before anything is written (`/api/transport/describe` with
     `plan: true`), and the sentence *nothing is copied until prep*; then
     Describe writes the description into the folder chosen in the
     sidebar.

  The cards are numbered as these five parts, each headed as its part. A value you typed for &lt;name&gt;
  before, which the forms' note brings back, is said above the stages' tabs
  — *Restored values you typed for &lt;name&gt; before: device SCF mixing weight
  0.07* — with *Use &lt;name&gt;'s own values* beside it, which puts back each
  value as &lt;name&gt; ran it, a value it never set blank. A field left blank is
  no value typed, never said.
  Citing anything that is not a transport calculation's folder leaves the
  extension: the page reads *NEW CALCULATION from &lt;citation&gt;*, every card
  as for a new calculation, and the voltages back to 0.0 — so the junction
  card's picker, while extending, says so on its button: *Choose another
  junction — leaves the extension…* *(the user, 2026-10-25)*. The rail
  speaks of the extension too: what it keeps (the seed's and the leads'
  results, the shared k-point grid, their SCF settings), what is yours (the
  device's and the transmission's tabs), and that prep copies in the groups
  the plan names and prepares the others here; the rail's advice for setting
  up a new calculation is not shown.
- **Task setup** echoes `reuses` with the junction it shows, not editable
  here, and keeps the same limits ([`web/task-setup.md`](?doc=web/task-setup.md)
  § 3). Its **Preview** is
  prep's answer, whole: each group *copied in* with its runs and size, or
  *prepared here* and why, and for a stage of points the points its first
  launch takes over — so what is copied, and what it costs, is seen before
  anything is written ([`web/task-setup.md`](?doc=web/task-setup.md) § 11.1).
- **The Results tab** reads a run copied in as any run of the calculation,
  *copied in from* beside the run's state on the ladder, never of its points,
  and the report's provenance naming the run each stage was copied in from, the
  point each point was taken over from, and what each point shares ([`web/results.md`](?doc=web/results.md) § 2.4, § 2.5).

## 12. What stays yours

- **Whether a finished result is worth reusing** — as for any run you build on
  ([`execution/job-system.md`](?doc=execution/job-system.md), *What stays yours*).
- **The finished calculation, while it is read** — at the prep that copies,
  and at the first launch of a stage of points that takes points over or of a
  transmission whose points share energies. Launched
  again or restored between the two, that launch takes from the newest run it
  finds, and says which. No verb of the new calculation writes in it; the one
  write any reader of a run may make — the run door's record of a run that
  ended unseen ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2) —
  is the finished calculation's own.

## 13. Within one calculation, and what this adds

A calculation that reuses nothing is unchanged. Reusing a finished one adds
**two acts** — a group copied in at prep, every run of its members; and a
transmission point's shared energies copied into its `shared/`, the rest
computed and the two joined by one door — and **widens one**: a stage of
points' first launch takes points over from the finished calculation's newest
run, as a warm launch takes them over from its own. Each copies, and every
record they leave names a run of this calculation but two that name the finished
one: a run's `.copied-from`, and a point's `taken_from` in its run's index.
