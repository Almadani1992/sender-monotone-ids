# Certified in-network intrusion detection with monotone trees and data-plane counters

Code and results for the paper *Certified In-Network Intrusion Detection for IoT Under Additive Evasion with Monotone Trees and Data-Plane Counters* (A. M. Al-madani and X. Ying, Hunan University).

A tree-ensemble detector is trained so that its score can only rise when the sender adds traffic (padding, inserted packets, decoy flows). With per-window counters that are counted and read at client packets and kept as a running maximum, the detector runs in a P4 switch and no additive sender can turn one of its alarms into a non-alarm.

## Layout

| Path | Content |
|---|---|
| `src/common.py` | NetFlow-v3 loading, direction profiles (`strict`, `trusted`), sender boxes, detectors, exact verifier |
| `src/counters.py` | window counters with the switch's semantics (exact or hashed) |
| `src/data.py` | data preparation, splits, thresholds |
| `src/experiments.py` | main experiment: all detectors, five seeds, matched false alarms |
| `src/bounds.py` | upper bound for any detector (LP) and in-sample oracle |
| `src/hostout.py` | leave-attacker-host-out check |
| `src/switch.py` | P4 program generator, table compiler, Python reference switch, bmv2 runner |
| `src/p4_attack.py` | packet-level attack search and joint replay through bmv2 |
| `src/check_fidelity.py` | checks that bmv2 and the reference model agree packet by packet |
| `src/make_tables.py` | all tables, statistics and numbers of the paper from `results/` |
| `src/run.py` | driver for all stages |
| `p4/` | the P4-16 program and its bmv2 build |
| `results/` | per-run results used in the paper |

## Requirements

Python 3.10 or later and `pip install -r requirements.txt`. The data-plane stages also need the BMv2 `simple_switch` and `p4c` (v1model).

## Data

The NetFlow-v3 versions of UNSW-NB15, BoT-IoT and ToN-IoT are available from the University of Queensland. Put the zip files in one folder.

## Reproducing the results

```bash
cd src
python run.py --data /path/to/zips runs bounds hostout   # detectors, bounds, held-out hosts
python run.py --data /path/to/zips p4                    # bmv2 replay and attack (ToN-IoT)
python make_tables.py ../results                          # tables and numbers -> results/tex
```

To check the switch against the reference model: `python check_fidelity.py strict trusted`.

The profile `strict` treats server replies as not trusted; `trusted` treats them as fixed (server-invisible insertion).

## Citation

If you use this code, please cite the paper (details will be added on publication).

## License

MIT
