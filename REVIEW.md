# Review guide

Worst outcome: a gameplay pixel (player, stick, puck, official, net) is altered, or a frame is edited using stale geometry after a cut. Second worst: a performance or quality number reported that was not measured.

- Every finding needs evidence: a file:line, a failing input, or a frame from actual output.
- Check that claimed numbers trace to a results file in `bench/results/` or `out/eval/`.
- Check that changes to `acceptance.toml`, `tests/acceptance/`, `scripts/check.py`, `.claude/` or CI were made by the owner.
- At most five nits. Bugs first.
