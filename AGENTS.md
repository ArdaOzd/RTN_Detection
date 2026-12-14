# Repository instructions

At task start, run `python3 scripts/check_project_memory.py`, then read [MEMORY.md](MEMORY.md) in-process. Return only non-sensitive facts needed for the task. Recheck changeable details against the relevant host, code, or official documentation when they affect the task.

For MetaCentrum login, data transfer, storage, PBS jobs, and software or services, start with the [local MetaCentrum guide](docs/metacentrum/README.md). Verify current queue limits, service availability, and policies using its official links when they affect the task.

Before finishing work that changes or discovers a durable fact, result, decision, or preference that future agents need, update the relevant memory entry. Replace superseded facts in place. Date the change and link to evidence or name the check and its scope. Record explicit user preferences with their scope and label inferences as such. Keep routine logs and transient job status out of the file.

## Heavy processing on Phoebe and FEL

Run every heavy task inside a scheduler allocation on the system doing the work. Use Slurm on Phoebe and OpenPBS on FEL (`cpuq` for CPU-only work, `workq` for GPU work). This includes large scans, preprocessing, benchmarks and analysis. Keep unscheduled login sessions for lightweight checks and submission.

1. **Size each job.** Use prior measurements or a small scheduled pilot to request enough wall time, CPUs, RAM, scratch space and any GPUs needed. Allow for setup, I/O, saving results and a reasonable margin. Avoid asking for queue maxima by default.
2. **Leave capacity for others.** Before submitting or scaling up, check live limits, contention and all of the user's running and queued jobs on that system. Include interactive sessions and array tasks across queues. Check each job and the combined peak demand of jobs that could overlap. Throttle arrays, stagger jobs or reduce concurrency to avoid monopolizing CPUs, memory, GPUs or shared I/O. On FEL, reserve the sole GPU only for stages that need it and avoid tying it up with back-to-back jobs.
3. **Stay within the grant.** Cap workers and nested library threads to the allocation. Monitor elapsed time, memory and CPU/GPU utilization, release idle resources promptly and adjust subsequent requests using those measurements.

### Shared compute capacity

The [2026-12-14 inventory and queue limits](MEMORY.md#hosts-and-schedulers) describe shared capacity. Recheck availability and account limits before sizing a job.

| System | Physical CPU cores and scheduler slots | Scheduler RAM per node | GPUs |
| --- | --- | --- | --- |
| Phoebe CPU nodes | 20 nodes × 64 cores (128 Slurm CPUs each). The `cpu` batch partition covers 17 of them, or 1,088 cores and 2,176 slots. | 503 GiB | None |
| Phoebe GPU nodes | 2 nodes × 64 cores (64 Slurm CPUs each) | 2,015 GiB | 8 × A100 80 GB per node, 16 total |
| FEL | 1 shared node with 8 cores (16 PBS CPUs) | 60.4 GiB | 1 × RTX 4090 24 GB |

## Sensitive data

Never print or display sensitive data, including in terminal output, tool calls and results, logs, chat, or reports. Never write sensitive data to project memory or any other agent memory. Use presence checks, status checks, or redacted placeholders when they suffice.

When editing project memory, use placeholders for accounts, private hosts, and machine-specific paths. Run `python3 scripts/check_project_memory.py --staged` before committing a memory edit. The check reports line numbers and finding types. Review the content in-process for sensitive values outside the configured patterns.
