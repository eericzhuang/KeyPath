# The demo

Four parts:
- **The walkthrough**, `demo/index.html`: one scrolling page, served by the API, that
  explains the project to someone who has never seen it, from the problem to the result.
- **The staff worklist**, `demo/worklist.html`: the full product screen, every lease
  and every number behind it. The walkthrough links to it at the end.
- **The live demo**, `demo/lab.html`: one resident at a time, scored live, with a few
  one-click "what ifs". See "The live demo" below.
- **The data files** the pages read: `demo/portfolio.json` and `demo/properties.json`
  (the demo seed, below), and `demo/story.json` (the story file, below).

## Run it

```bash
python -m training.generate_synthetic --properties 60 --out data/synthetic   # once
python -m training.train                                                     # once: writes models/
uvicorn app.main:app              # then open http://127.0.0.1:8000/
```

The pages need no build step and no internet connection. Steps 1 to 3 of the walkthrough
come from `demo/story.json` and show even without the models; steps 4 and 5 call the API.

## The walkthrough

Five steps, one screen each; the header jumps between them.

1. **The problem.** What one move-out costs the owner under `roi_demo_v1` ($4,050), and
   what the engine does about it: resident activity, two models, a suggested action with its
   value, and a person who decides.
2. **The data.** Why it is simulated, how big it is, how many events of each kind, and
   the simulator's hidden rules for who leaves. Then two residents, month by month: one
   who renewed and one who moved out.
3. **Training.** How a finished lease becomes training examples (one snapshot at each of
   10 points before its end), what the renewal model learned matters most, how good it
   is (AUC by time left, calibration), the risk it gave the two residents as their
   lease ends neared, and what the maintenance model learned.
4. **Checking.** KeyPath's ten scenarios from `GET /scenarios`: KeyPath's action next
   to ours, the value to the owner, and a check mark (10/10).
5. **The result.** `demo/portfolio.json` scored live by `POST /portfolio`: residents who
   may not renew, repairs that need attention, the cost of the suggested actions and the
   expected savings. Then a card for each resident who needs attention (`POST /score`),
   with the reasons and the suggested step. Resident B from step 2 comes first: the engine
   flags them before they give notice.

## The staff worklist

**Worklist tab.** The page sends `demo/portfolio.json` to `POST /portfolio` and shows:
- **Summary cards:**
  - leases scored;
  - leases likely to leave (risk ≥ 50);
  - maintenance flags;
  - expected net owner value;
  - the ROI multiple.
- **The leases, highest risk first:**
  - a filter by property;
  - a "needs attention" filter.
- **A lease's detail** (click a row; sent to `POST /score`):
  - **Scores:** renewal risk with its confidence and reasons, and maintenance risk
    with its reasons.
  - **The action:** each step with its cost and why.
  - **Owner value:** retention and maintenance ROI. "How we got this number" opens
    every formula step and input, each marked fact or assumption.
- **Approve / Reject:** the status changes on screen only. Nothing is sent anywhere.
- **As of:** pick a date, or step a month at a time. The page sends the same file
  again with the new date (see "Moving through time" below).

**KeyPath scenarios tab.** From `GET /scenarios`:
- **The headline:** how many of S01–S10 match KeyPath (10/10).
- **One row per scenario:**
  - renewal risk and confidence, KeyPath's next to ours;
  - a check mark each for maintenance level, action and ROI.
- **Click a row** to see KeyPath's reasons next to ours, and the scenario's inputs.

## The live demo

Open http://127.0.0.1:8000/demo/lab.html. A short, hands-on demo: one screen, one
resident at a time. `lab.html?lease=lease_00044&asOf=2026-12-01` opens a resident on
a date.

- **Residents**, on the left, ranked by renewal risk on the demo date (`POST /portfolio`).
- **The resident** (`POST /score`):
  - three cards: renewal risk (a prediction, or "Settled" when a signed renewal or a
    notice decides it), maintenance, and the expected value to the owner;
  - **Why**: the reasons behind the scores;
  - **Suggested next step**, with its cost. Approve and Dismiss change the screen only.
- **What if…?** Four toggles, each adding an event just before the date being viewed:
  gives notice, signs the renewal, misses a rent payment (the latest rent charged is
  left unpaid), reports a repeat heating problem. The cards show what each was before,
  and a summary says what changed, or why nothing did.
- **Risk over the lease**: the resident's real history, scored every 30 days. Click a
  point to view the resident on that date; "Back to the demo date" returns.
- **How is the value calculated?** (folded): the value in plain words, and one slider
  for the assumption it depends on most, how much the step helps
  (`POST /roi/retention`).
- **Timeline**, at the bottom: what the model can see on the date viewed, newest first,
  in plain words (rent paid on time or late, overdue rent, bounced payments, repairs,
  renewal offers, rewards; monthly rent charges are left out). What-if events are
  tagged, repairs from an earlier resident of the same unit are marked, and a note
  counts the later events the model can't see yet.

What-ifs and decisions stay in the browser: nothing is saved. Every number uses
KeyPath's illustrative assumptions (`roi_demo_v1`). For every lease at once, use the
staff worklist; for every endpoint, `/docs`. `tests/test_api_demo.py` checks that the
page calls only endpoints that exist.

## The story file

Code: `training/demo_story.py`. File: `demo/story.json`. Tests: `tests/test_demo_story.py`.

The training data and the models are not in git, so what the walkthrough shows about
them is written to a committed file:

```bash
python -m training.demo_story     # after training.train; rewrites demo/story.json
```

- **turnover:** what one move-out costs, from `roi_demo_v1`.
- **data:** counts from `data/synthetic`: properties, units, residents, leases, events
  by kind, and the months covered.
- **examples:** two residents from the demo seed (never trained on), picked for contrast:
  - **stayed:** renewed, paid on time every month, had a repair; the lowest risk 120
    days before the end (lease_00024, 21);
  - **left:** moved out after late rent and repairs; the risk rose steadily the most as
    problems piled up, ending at 70 or more (lease_00010, 37 → 95).

  Each has its 12 months (rent on time, late, overdue or bounced; repairs, rewards,
  the renewal offer, the signature or the notice) and the risk the models gave it 270,
  180, 120, 90, 60 and 30 days before the end.
- **renewal** and **maintenance:** read from `models/`: what each learned from, the
  inputs that move the renewal score most, AUC (overall and by days left),
  calibration, and the maintenance model's urgent chance by category.

Generation and training are deterministic, so the file changes only when the code does.
Rerun the command after retraining.

## The seed file

Code: `training/demo_seed.py`. Files: `demo/portfolio.json`, `demo/properties.json`.
Tests: `tests/test_demo_seed.py`.

`demo/portfolio.json` is a small synthetic portfolio for the demo UI (issue #12, phase
2). It is a ready-to-send `POST /portfolio` body (`docs/api.md`), so the UI can send it
without any changes. It plays the "seeded landlord test account" the KeyPath product
guide recommends (section 3).

```bash
python -m training.demo_seed      # rewrites demo/portfolio.json and demo/properties.json
```

The files are committed, so the UI doesn't need to run Python. Rerun the command after
changing the generator. A test fails until you do.

### What's in it

- **Size:** 5 properties, 46 leases and 3,714 events.
- **Properties:** Oak Place and Willow Commons (Memphis), Cedar Apartments and Maple
  Place (Columbus), and Maple Apartments (St. Louis).
- **Format:** each lease comes with its unit and its events. Records keep the
  snake_case fields of the synthetic data, so they match `app/schemas/models.py`.
- **IDs only:** like all our synthetic data, it has no names or personal details.

| Setting | Value | Why |
|---|---|---|
| Seed | 2037 | Not the training seed (42) or the holdout seed (7), so the demo never scores leases the models were trained on |
| `asOf` | 2026-12-01 | Every lease in the file is running on this date |
| Lease status | `active` for every lease | On `asOf` the outcome isn't known yet. Scoring never reads the status |
| Lease ends | One or more leases ending in each of the next 12 months | The worklist shows leases at every stage |
| History | From January 2025 to the end of June 2027 | Covers events before and after `asOf` (see below) |

### What the demo shows

Scored on 2026-12-01 with the models trained on the default data (60 properties,
seed 42):

- **Every recommended action appears at least once**, including both maintenance
  actions. A test checks this.
- **Renewal risk:**
  - risk runs from 5 to 100;
  - 41 leases are scored by the model and 5 by rule (a renewal already signed, or
    notice given).
- **Maintenance risk:**
  - one high: lease_00044, an HVAC request, together with a renewal risk of 72;
  - one medium: lease_00002, an electrical request;
  - the other 44 are low.
- **Riskiest leases:**
  - lease_00082 (risk 100, 31 days left);
  - lease_00079 (notice given, 95);
  - lease_00118 (86, 90 days left, "Human review + renewal outreach").
- **Portfolio ROI** (KeyPath's illustrative assumptions, `roi_demo_v1`):

  | | Results | Net | ROI multiple |
  |---|---|---|---|
  | Retention | 46 | $3,463.20 | 11.74x |
  | Maintenance | 2 | $440.00 | 4.40x |
  | Combined | 48 | $3,903.20 | 9.88x |

### Moving through time

The file includes each lease's events after `asOf`. They run until the simulation ends
in June 2027, and scoring ignores them until `asOf` passes them. So the demo can
change `asOf` and send the same file again. Leases then near their end, renewal
offers go out, and signed renewals or notices turn into the rule-based scores.

A lease whose end date has passed is skipped (`skipped` in the response). The file
holds only the leases running on 2026-12-01, not the leases that follow them. At
2027-02-01, 42 leases are scored and 4 skipped; at 2027-04-01, 28 and 18.

### Property names

`POST /portfolio` takes only leases, units and events. The property names and
cities are in a separate file, `demo/properties.json`, which only the page reads.
