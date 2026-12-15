# Experiment archive

The [December 5 snapshot](https://github.com/dct-cell/acg2026-unified-physics/tree/adfc682355060fcec3898041bdf1662dc9bc7a93) keeps the exploratory scenes, A/B comparisons and server scripts together with the versions they used. The old scripts depend on intermediate files from earlier runs. Use [the final demo script](../reproduce_final.sh) for a fresh run.

| Original round | What the final film uses |
| --- | --- |
| [R7](https://github.com/dct-cell/acg2026-unified-physics/blob/adfc682355060fcec3898041bdf1662dc9bc7a93/experiments/r7.sh) | The 17-litre backyard simulation and the buoyancy clip and measurements |
| [R9](https://github.com/dct-cell/acg2026-unified-physics/blob/adfc682355060fcec3898041bdf1662dc9bc7a93/experiments/r9.sh) | Final backyard camera, longer balloon simulation and particle view |
| [R10](https://github.com/dct-cell/acg2026-unified-physics/blob/adfc682355060fcec3898041bdf1662dc9bc7a93/experiments/r10.sh) | Dam break at 240 Hz, slow replay, two comparisons and the five-second trim in the compilation |

To inspect the old code without changing branches, run this from the repository root with the full Git history available.

```bash
git archive --format=tar.gz --prefix=pre-cleanup-adfc682/ -o experiments/archive/snapshot.tar.gz adfc682
```

Only this index is tracked in the archive directory. Extract the snapshot separately to keep old scripts and their output paths away from the current project.
