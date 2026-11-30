# Compaction (v2g) and tau sweep

v2f is main at caed185 (idea 2 screening with an early exit in step 3). v2g adds proposal step v4: `cub::DeviceSelect::If` collects the (pair, grid block) tasks that pass the idea 2 test, and step 3 launches one block per surviving task. Both were built with `DENSITY_SCREEN_TAU = 1e-14` (the value in the code) and, for this experiment only, with 1e-13, 1e-12, 1e-11 and 1e-10 in separate copies; the repository keeps 1e-14. All runs were in one V100 job, median of 3, plus Nsight Systems per kernel on water16.

## Results

water16_631gs, step 3:

| tau | tasks skipped | v2f (ms) | v2g (ms) | max_err | exchange energy error (Ha) |
|---|---:|---:|---:|---:|---:|
| 1e-14 | 15.4% | 1285.8 | 1282.7 | 9.6e-13 | -2.6e-13 |
| 1e-13 | 21.1% | 1199.5 | 1194.2 | 7.7e-12 | -4.3e-13 |
| 1e-12 | 27.4% | 1103.0 | 1095.7 | 6.7e-11 | -4.8e-12 |
| 1e-11 | 34.1% | 1000.6 | 990.7 | 5.8e-10 | 6.4e-11 |
| 1e-10 | not printed | 883.0 | 871.1 | 8.9e-9 FAIL | 5.6e-10 |

On water4_631gs, 3.6% to 9.4% of tasks are skipped from 1e-14 to 1e-11, step 3 goes from 20.0 to 17.5 ms (v2f), and 1e-10 fails (max_err 7.45e-9). Nothing is skipped on the water1 systems, so tau does not affect them.

## Observations

1. v2g runs exactly the same tasks as v2f (8,237,189 of 9,737,835 kept on water16, matching an independent CPU count), so max_err is identical on every system and tau.
2. compute-sanitizer memcheck and initcheck are clean on water1_631gs and water4_631gs. The failures at 1e-10 are numerical (max_err above the 1e-9 tolerance), not bugs.
3. Each 10x increase in tau skips about 6% more tasks and makes step 3 7 to 12% faster. Going from 1e-14 to 1e-11 makes it 22% faster on water16.
4. max_err grows about 10x for each 10x increase in tau and crosses the 1e-9 tolerance between 1e-11 and 1e-10, on both water4 and water16.
5. At 1e-11 water16 passes with only a 1.7x margin, and the error grows with system size, so larger molecules would likely fail there.
6. 1e-12 keeps a 15x margin on water16 and makes step 3 14% faster.
7. The exchange energy errors are at most 5.6e-10 Ha, far below the 0.1 kcal/mol (1.6e-4 Ha) target, so the 1e-9 max_err rule limits tau, not the chemistry.
8. Compaction makes step 3 0.2% (1e-14) to 1.3% (1e-10) faster on water16 and slightly faster on water4, but up to 0.1 ms slower on the water1 systems (extra selection launches, memset and count copy).
9. In v2f a skipped block exits almost for free (about 3 ns, against about 160 ns for an ss block that does work), so the early exit already saves about 98% of the skipped work and compaction cannot save much more.
10. The CUB selection costs about 0.5 ms per K build.
11. Per class at 1e-14, ss, pp and dp get 2 to 3 ms faster with compaction while ps and ds get 2 to 3.5 ms slower, probably from the task load and division at the start of each block. At 1e-11 nearly every class gets faster.
12. Compaction's gain grows with the fraction of skipped tasks, so it depends on tau and would be more useful for bigger systems such as water32.
13. ss and ps are 77% of step 3. From 1e-14 to 1e-11, ss gets 24% faster, ps 21% and ds 22%. Both are limited by memory traffic to F and G, mostly the atomicAdds.
14. Per grid point about 79% of the contributions are negligible, but the per-block bound skips only 15 to 34% of the tasks, so screening could skip much more.
15. The nsys totals (1376.6 ms for v2f at 1e-14) are higher than the sweep (1285.8 ms) because they time one profiled first build. Use the sweep for speed and nsys for the per-class breakdown.
16. The failed runs are timed from a single run and print no skip fraction, and no system larger than water16 was tested.

## Next steps and decisions

- Compaction helps more with a looser tau or larger molecules.
- The tau choice belongs to the chemistry side. 1e-12 looks like the best candidate, but it should be checked on a bigger system first (for example water32_631gs from tools/export_system.py), since the error grows with size. Until then the code stays at 1e-14.
- A tighter bound or finer Fmax blocks (say 32 points) could close the screening gap, and it's worth estimating the gain on the CPU before building it.
- **Cutting the traffic to G in ss and ps, for example with a shared-memory reduction instead of an atomicAdd per point and pair, is probably the next real speedup.**
- A small fix: have the driver print the screening line before the K check, so failed runs still report it.
- Optionally, add 3e-12 and 3e-11 to the sweep and repeat it to get error bars on the compaction gain.
