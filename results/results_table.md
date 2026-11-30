Held-out seeds 10000..10099, 100 paired trials per condition and method; 95% Wilson CIs for rates, paired bootstrap (10k) for differences. Pooled = all nonzero impulses [4.0, 10.0, 14.0, 20.0] N·s. Parameters: s_B = 0.3617, d_min = 0.5.

| method | fall rate (pooled) | task success (pooled) | drop (pooled) | energy [J] | completion time [s] | peak torque / limit | min margin |
|---|---|---|---|---|---|---|---|
| A: manipulation-agnostic (s = 1) | 54.8% [49.9, 59.6] (n=400) | 44.5% [39.7, 49.4] (n=400) | 0.0% [0.0, 1.0] (n=400) | 53.68 | 0.522 (n=400) | 0.77 | -10.00 |
| B: fixed slowdown (s = s_B) | 44.5% [39.7, 49.4] (n=400) | 55.5% [50.6, 60.3] (n=400) | 0.0% [0.0, 1.0] (n=400) | 43.84 | 1.148 (n=269) | 0.66 | -2.25 |
| C: margin-aware scheduler | 47.2% [42.4, 52.1] (n=400) | 52.5% [47.6, 57.3] (n=400) | 0.0% [0.0, 1.0] (n=400) | 41.34 | 1.197 (n=211) | 0.74 | -2.36 |

**Fall rate by impulse**

| impulse [N·s] | A: manipulation-agnostic (s = 1) | B: fixed slowdown (s = s_B) | C: margin-aware scheduler |
|---|---|---|---|
| 0 | 0.0% [0.0, 3.7] (n=100) | 0.0% [0.0, 3.7] (n=100) | 0.0% [0.0, 3.7] (n=100) |
| 4 | 17.0% [10.9, 25.5] (n=100) | 0.0% [0.0, 3.7] (n=100) | 0.0% [0.0, 3.7] (n=100) |
| 10 | 50.0% [40.4, 59.6] (n=100) | 28.0% [20.1, 37.5] (n=100) | 33.0% [24.6, 42.7] (n=100) |
| 14 | 62.0% [52.2, 70.9] (n=100) | 50.0% [40.4, 59.6] (n=100) | 57.0% [47.2, 66.3] (n=100) |
| 20 | 90.0% [82.6, 94.5] (n=100) | 100.0% [96.3, 100.0] (n=100) | 99.0% [94.6, 99.8] (n=100) |

**Task success by impulse**

| impulse [N·s] | A: manipulation-agnostic (s = 1) | B: fixed slowdown (s = s_B) | C: margin-aware scheduler |
|---|---|---|---|
| 0 | 100.0% [96.3, 100.0] (n=100) | 100.0% [96.3, 100.0] (n=100) | 100.0% [96.3, 100.0] (n=100) |
| 4 | 83.0% [74.5, 89.1] (n=100) | 100.0% [96.3, 100.0] (n=100) | 100.0% [96.3, 100.0] (n=100) |
| 10 | 49.0% [39.4, 58.7] (n=100) | 72.0% [62.5, 79.9] (n=100) | 67.0% [57.3, 75.4] (n=100) |
| 14 | 36.0% [27.3, 45.8] (n=100) | 50.0% [40.4, 59.6] (n=100) | 42.0% [32.8, 51.8] (n=100) |
| 20 | 10.0% [5.5, 17.4] (n=100) | 0.0% [0.0, 3.7] (n=100) | 1.0% [0.2, 5.4] (n=100) |

**Paired differences (C minus baseline), pooled nonzero impulses**

| comparison | Δ fall | Δ success | Δ energy [J] | Δ completion time [s] |
|---|---|---|---|---|
| C − A | -7.5 pp [-11.5, -3.5] | +8.0 pp [+4.0, +12.2] | -12.3 J [-13.8, -10.8] | +0.7 s [+0.6, +0.7] |
| C − B | +2.7 pp [+0.5, +5.0] | -3.0 pp [-5.5, -0.7] | -2.5 J [-3.2, -1.8] | +0.0 s [+0.0, +0.1] |

**Balance regions under load**: area of the normalised (δ, v) region relative to no load (headline measure); in brackets, the IK-infeasible fraction of the grid and the common-domain ratio (recoverable grid cells counted only where both conditions are IK-feasible)

| factor | setting | sagittal | lateral |
|---|---|---|---|
| static object mass | 0 kg object | 0.997 [ik-inf 0.00; common 0.987] | 1.007 [ik-inf 0.46; common 1.016] |
| static object mass | 0.25 kg object | 0.999 [ik-inf 0.00; common 0.987] | 0.996 [ik-inf 0.46; common 1.000] |
| static object mass | 0.5 kg object | 1.001 [ik-inf 0.00; common 1.000] | 0.995 [ik-inf 0.46; common 1.000] |
| static object mass | 1 kg object | 1.002 [ik-inf 0.00; common 1.000] | 0.994 [ik-inf 0.46; common 1.000] |
| static object mass | 1.5 kg object | 1.004 [ik-inf 0.00; common 1.013] | 0.992 [ik-inf 0.46; common 1.000] |
| static object mass | 2 kg object | infeasible | infeasible |
| dynamic manipulation (task speed) | task speed s=0.05, start phase p0=0 | 0.997 [ik-inf 0.00; common 0.987] | 0.995 [ik-inf 0.46; common 1.000] |
| dynamic manipulation (task speed) | task speed s=0.05, start phase p0=0.25 | 0.997 [ik-inf 0.00; common 0.987] | 1.005 [ik-inf 0.46; common 1.016] |
| dynamic manipulation (task speed) | task speed s=0.05, start phase p0=0.5 | 0.965 [ik-inf 0.00; common 0.949] | 0.912 [ik-inf 0.46; common 0.902] |
| dynamic manipulation (task speed) | task speed s=0.05, start phase p0=0.75 | 0.930 [ik-inf 0.00; common 0.910] | 0.870 [ik-inf 0.46; common 0.885] |
| dynamic manipulation (task speed) | task speed s=0.25, start phase p0=0 | 0.996 [ik-inf 0.00; common 0.987] | 0.988 [ik-inf 0.46; common 1.000] |
| dynamic manipulation (task speed) | task speed s=0.25, start phase p0=0.25 | 0.995 [ik-inf 0.00; common 0.987] | 0.966 [ik-inf 0.46; common 0.967] |
| dynamic manipulation (task speed) | task speed s=0.25, start phase p0=0.5 | 0.927 [ik-inf 0.00; common 0.910] | 0.849 [ik-inf 0.46; common 0.836] |
| dynamic manipulation (task speed) | task speed s=0.25, start phase p0=0.75 | 0.914 [ik-inf 0.00; common 0.885] | 0.896 [ik-inf 0.46; common 0.902] |
| dynamic manipulation (task speed) | task speed s=0.5, start phase p0=0 | 0.992 [ik-inf 0.00; common 0.987] | 0.856 [ik-inf 0.46; common 0.869] |
| dynamic manipulation (task speed) | task speed s=0.5, start phase p0=0.25 | 0.932 [ik-inf 0.00; common 0.936] | 0.784 [ik-inf 0.46; common 0.820] |
| dynamic manipulation (task speed) | task speed s=0.5, start phase p0=0.5 | 0.848 [ik-inf 0.00; common 0.846] | 0.783 [ik-inf 0.46; common 0.770] |
| dynamic manipulation (task speed) | task speed s=0.5, start phase p0=0.75 | 0.918 [ik-inf 0.00; common 0.897] | 0.907 [ik-inf 0.46; common 0.902] |
| dynamic manipulation (task speed) | task speed s=0.75, start phase p0=0 | 0.572 [ik-inf 0.00; common 0.564] | 0.080 [ik-inf 0.46; common 0.098] |
| dynamic manipulation (task speed) | task speed s=0.75, start phase p0=0.25 | 0.681 [ik-inf 0.00; common 0.692] | 0.709 [ik-inf 0.46; common 0.705] |
| dynamic manipulation (task speed) | task speed s=0.75, start phase p0=0.5 | 0.755 [ik-inf 0.00; common 0.756] | 0.854 [ik-inf 0.46; common 0.885] |
| dynamic manipulation (task speed) | task speed s=0.75, start phase p0=0.75 | 0.942 [ik-inf 0.00; common 0.936] | 0.907 [ik-inf 0.46; common 0.902] |
| dynamic manipulation (task speed) | task speed s=1, start phase p0=0 | 0.373 [ik-inf 0.00; common 0.423] | 0.000 [ik-inf 0.46; common 0.000] |
| dynamic manipulation (task speed) | task speed s=1, start phase p0=0.25 | 0.571 [ik-inf 0.00; common 0.590] | 0.678 [ik-inf 0.46; common 0.705] |
| dynamic manipulation (task speed) | task speed s=1, start phase p0=0.5 | 0.717 [ik-inf 0.00; common 0.718] | 0.901 [ik-inf 0.46; common 0.885] |
| dynamic manipulation (task speed) | task speed s=1, start phase p0=0.75 | 0.956 [ik-inf 0.00; common 0.923] | 0.905 [ik-inf 0.46; common 0.902] |
| arm extension | hand 0.280 m forward (0% of reach) | 1.001 [ik-inf 0.00; common 1.000] | 0.995 [ik-inf 0.46; common 1.000] |
| arm extension | hand 0.337 m forward (33% of reach) | 0.993 [ik-inf 0.00; common 0.974] | 1.117 [ik-inf 0.38; common 0.984] |
| arm extension | hand 0.393 m forward (67% of reach) | 1.004 [ik-inf 0.00; common 1.013] | 0.992 [ik-inf 0.46; common 1.000] |
| arm extension | hand 0.450 m forward (100% of reach) | 0.988 [ik-inf 0.00; common 0.974] | 0.990 [ik-inf 0.46; common 1.000] |
