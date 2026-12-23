# Football Body Intelligence Platform

**Finalist, AWS World Sports Innovation Cup 2026.** Challenge 2: Unlock the Power of 3D Football Data

We used 3D skeleton data from five Bundesliga matches to measure how often players turn their head to scan, and built an experimental score for body posture while pressing.

> **Status:** The hackathon is over and the project is closed. We no longer have access to the match data or the AWS account. The code and tests remain available. The pipeline and dashboard do not run without the data.

![AWI by position group and the 15 players with the highest average AWI](figures/awi_analysis.png)

*AWI (head scans per minute) in five matches, for players tracked for at least 50% of a half.*

---

## The Two Metrics

| Metric | What it measures | Status |
|--------|------------------|--------|
| **AWI** (Awareness Index) | Head turns of at least 45 degrees within 0.5 seconds, per minute | Experimental, results below |
| **PQI** (Pressure Quality Index) | Body orientation, knee stance and proximity while pressing, 0 to 100 | Experimental, **published values not valid** |

Both need head and joint positions, which standard 2D tracking does not contain.

## Known Issue: PQI Values Are Not Valid

*Found in December 2026.* A likely unit error in the distance calculation in `src/pressure_pipeline.py` means that the 5 m limit did not exclude anyone. In our results, every tracked frame counts as pressing, so PQI describes the whole half instead of press actions.

- **Affected:** all PQI values, sub-scores and rankings, the "elite quadrant" and the AWI-PQI correlation. This includes the material in `submission/`, `notebooks/`, `figures/` and the dashboard, which we left as submitted.
- **Not affected:** AWI. It uses angles only.
- **Not fixed:** we cannot check the raw positions or recompute the values without the match data.
- **Separate weakness:** a press only means "close to the ball", so the player on the ball and their teammates can count as pressing too.

---

## AWI Results

All values cover 168 player-halves with at least 50% tracking coverage, unless stated otherwise.

| Finding | Value |
|---------|-------|
| Median | 12.6 scans/min (range 3.3 to 26.9) |
| Highest position group | Defensive midfielders, mean 16.0 scans/min |
| Lowest position group | Goalkeepers, mean 5.9 scans/min |
| Consistency between halves | r = 0.854 (69 player-matches) |
| Five seconds before a pass | 19.0 scans/min against 12.1 over the half, +57% (160 player-halves with pass data, no coverage filter) |

### How far the evidence goes

- **Consistent between halves.** Players who scan often in the first half also do so in the second half of the same match. Part of this reflects position. It shows a repeatable measure, not that AWI measures awareness.
- **More scanning before passes.** This fits scanning before a decision, but does not prove it. A scan already under way when the five-second window starts counts as a new one, so the rise is somewhat overstated. Earlier project material quotes +59%; the stored notebook output supports +57%.
- **The 45 degree threshold is not independently validated.** We set it so that AWI rates fall in the range reported by [Jordet et al. (2020)](https://doi.org/10.3389/fpsyg.2020.553813) for English Premier League players, about 26 scans/min. Agreement with that study is therefore a sanity check. Only our highest values reach that mean. The study counts scans in the ten seconds before receiving the ball, while AWI covers the whole half.

### Limitations

- Five matches, and no comparison with scans coded by hand from video.
- Head angles are projected onto the pitch plane, which compresses 3D turns.
- Occlusion, for example in headers and sprints, removes frames.
- AWI counts every head turn, with or without the ball nearby.

**Next step if data becomes available:** code head scans by hand on video for every position group and compare them with AWI.

---

## Run the Tests

The tests are the part that runs without AWS access or match data.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -v
```

334 unit and property-based tests. They check the code against synthetic inputs and did not catch the PQI issue above, which comes from the units of the real data.

With your own `results/awi_full.csv` and `results/pqi_full.csv`, the dashboards start with:

```bash
bash dashboard/run_dashboard.sh                 # full dashboard, http://localhost:8501
streamlit run dashboard/broadcast_demo.py       # broadcast overlay demo only
```

The full AWS setup, pipeline steps and deployment notes are in [REPRODUCE.md](REPRODUCE.md).

---

## How It Works

```
S3 (TF15 Parquet, ~4 GB per match)
  -> SageMaker Processing: 10 parallel jobs (5 matches x AWI + PQI), ~15-20 min
  -> awi_full.csv + pqi_full.csv
  -> analysis notebooks, Streamlit dashboard, Bedrock narratives
```

**AWI** takes the head direction from the nose and neck, with the ears as a fallback. It smooths the direction over 11 frames (0.22 s) and counts a scan when the head turns at least 45 degrees within 25 frames (0.5 s at 50 fps). One sustained turn counts once.

**PQI** is defined for spells of at least 10 frames (0.2 s) within 5 m of the ball:

| Sub-score | Weight | Formula |
|-----------|--------|---------|
| Orientation | 40% | `max(0, 100 - (angle_to_carrier / 90) x 100)` |
| Stance | 30% | `100 x exp(-0.5 x ((knee_flex - 130) / 25)^2)` |
| Proximity | 30% | `max(0, 100 x (1 - distance_m / 5.0))` |

## Repository

| Path | Content |
|------|---------|
| `src/` | Metric computation, TF15 parser, pipeline logic |
| `scripts/`, `pipelines/`, `Dockerfile` | SageMaker jobs and container |
| `notebooks/` | Analysis with stored outputs, local pipeline fallback |
| `dashboard/` | Streamlit dashboard and broadcast overlay demo |
| `tests/` | 334 tests, no AWS required |
| `figures/` | Eight analysis figures; those showing PQI are affected by the known issue |
| `submission/` | PRFAQ and slides as submitted |

## Data

TRACAB TF15 skeleton data (50 fps) of five Bundesliga matches, provided by DFL for the hackathon: FCB-HSV, BVB-VFB, SGE-FCB, SGE-FCU and FCU-FCB. This repository contains no match data and no result files.
