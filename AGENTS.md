# Studio development

Read `docs/local_development.md` first. Use an independent checkout and Git index.
The validated execution plan is authoritative. Reuse maintained operators and
`ExecutionGraph`; adapters observe their state and outputs. Preserve step IDs,
sequence/lineage/timing, observable inference errors, provenance and cancellation
cleanup. Unsupported configurations must fail explicitly. Keep fake inference,
recorded playback and live inference explicit. Keep endpoints and credentials
server-side; never stage credentials, checkpoints, environments or run artifacts.
On Oscar follow `/oscar/AGENTS.md`, acquire the site agent lock and obtain approval
for a concrete Slurm script before submitting compute work. Never use sudo.
