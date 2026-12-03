# Run and diagnose MetaCentrum PBS jobs

Run `qsub` and `qstat` from a MetaCentrum frontend. Use the frontend to prepare files and inspect results. Run substantial work in a batch job or an interactive allocation on a compute node. A frontend's `~` belongs to its native storage. Use the same frontend for upload, submission, and retrieval, or record the absolute `/storage/…` path. [Getting started with HPC](https://docs.metacentrum.cz/en/docs/computing/run-basic-job) · [Frontend-storage relationship](https://docs.metacentrum.cz/en/docs/computing/infrastructure/frontend-storage)

## Submit and retrieve a small batch job

This example counts three lines with standard tools on a single CPU. Save the following locally as `count.pbs`. Put `#PBS` directives before shell commands. PBS sets `PBS_O_WORKDIR` to the directory where you run `qsub` and `SCRATCHDIR` to the job's scratch directory. The script stages its input, writes a result named by job ID, and cleans scratch after the result is copied to storage. [Batch walkthrough and output files](https://docs.metacentrum.cz/en/docs/computing/run-basic-job) · [Scratch cleanup](https://docs.metacentrum.cz/en/docs/computing/jobs/trap-command)

```bash
#!/bin/bash
#PBS -N pbs_line_count
#PBS -l select=1:ncpus=1:mem=1gb:scratch_local=1gb
#PBS -l walltime=00:10:00

set -eu
: "${PBS_O_WORKDIR:?}" "${SCRATCHDIR:?}" "${PBS_JOBID:?}"

cp "$PBS_O_WORKDIR/input.txt" "$SCRATCHDIR/"
cd "$SCRATCHDIR"
awk 'END {print NR}' input.txt > line_count.txt

result="$PBS_O_WORKDIR/results/$PBS_JOBID.count"
cp line_count.txt "$result"
printf 'Saved %s\n' "$result"
clean_scratch
```

On your computer, make a tiny input and check the script before transfer. Replace `YOUR_LOGIN` with your MetaCentrum username. `bash -n` checks shell syntax. Use the [Qsub assembler](https://docs.metacentrum.cz/en/docs/computing/resources/qsub-compiler) to check the PBS resource request.

```bash
printf '%s\n' alpha beta gamma > input.txt
bash -n count.pbs
file count.pbs
awk 'END {print NR}' input.txt

remote=YOUR_LOGIN@tarkil.metacentrum.cz
ssh "$remote" 'mkdir -p "$HOME/pbs-line-count/results"'
scp count.pbs input.txt "$remote:pbs-line-count/"
ssh "$remote"
```

On the frontend, submit once and record the full ID printed by `qsub`. Stage input files in a stable run directory. The script copies inputs when the job runs, so changing those files while it waits can change what the job processes. [Submitting and watching jobs](https://docs.metacentrum.cz/en/docs/computing/run-basic-job#step-5-submit-the-job-and-watch-it) · [Which input version does a job use?](https://docs.metacentrum.cz/en/docs/support/faqs-content/input-files-modify-after-jobstart)

```bash
cd "$HOME/pbs-line-count"
job_id=$(qsub count.pbs) && printf '%s\n' "$job_id"
qstat -xf "$job_id"
```

When `job_state = F`, check `Exit_status = 0` and read the result. A successful submission only means PBS accepted the request. The script writes the `.count` file. PBS normally returns standard output and error to the submission directory as `pbs_line_count.o<number>` and `pbs_line_count.e<number>`. [Job monitoring and exit status](https://docs.metacentrum.cz/en/docs/computing/advanced) · [Finished jobs](https://docs.metacentrum.cz/en/docs/computing/jobs/finished-jobs)

```bash
qstat -xf "$job_id" | grep -E 'job_state|Exit_status|resources_used'
cat "results/$job_id.count"
```

Exit the SSH session. On your computer, substitute the ID printed by `qsub` and retrieve the result. The expected contents are `3`. [Retrieve job results](https://docs.metacentrum.cz/en/docs/computing/run-basic-job#step-6-collect-the-results)

```bash
job_id=PASTE_FULL_JOB_ID
scp "$remote:pbs-line-count/results/$job_id.count" .
cat "$job_id.count"
```

## Choose resources and a queue

In `select=1:ncpus=4:mem=8gb:scratch_local=10gb`, the leading `1` requests one chunk. The CPU, RAM, and scratch values apply to each chunk. `walltime` applies to the whole job and counts running time. A license such as `-l matlab=1` is another job-wide request. Options passed to `qsub` override the corresponding script directives. [PBS resources](https://docs.metacentrum.cz/en/docs/computing/resources/resources) · [Resource specification methods](https://docs.metacentrum.cz/en/docs/computing/advanced#resource-specification-methods)

| What the job needs | Example | If omitted in a normal queue |
| --- | --- | --- |
| CPU slots in each chunk | `ncpus=4` | `1` |
| RAM in each chunk | `mem=8gb` | 400 MB |
| Maximum elapsed runtime | `-l walltime=04:00:00` | 24 hours |
| Working space for input, temporary files, and output | `scratch_local=10gb` | Small system directory with no guaranteed scratch capacity |

Use one chunk for a serial or multithreaded program. Size requests from a representative pilot job and compare `Resource_List.*` to `resources_used.*`. Limit application threads to the allocated CPUs. Add headroom for larger inputs and checkpoint writes. Request `scratch_local` for ordinary I/O and `scratch_ssd` for I/O-heavy workloads. `scratch_shm=true` uses RAM that must fit in the memory request. Save outputs to regular storage before cleaning scratch. [Sizing a job](https://docs.metacentrum.cz/en/docs/computing/run-basic-job#how-much-should-i-ask-for) · [Scratch storage types](https://docs.metacentrum.cz/en/docs/computing/infrastructure/scratch-storages)

For input reused across several independent jobs, the dedicated scratch guide and October 2026 announcement cover `multijob=brno`, `multijob=plzen`, and `multijob=global`. Create and reuse a project path in the corresponding multijob directory. PBS does not set that path as the job's scratch directory. Keep a copy of durable inputs and results on regular storage. The Bee cluster's former `scratch_shared` plus `cl_bee=True` configuration was retired in September 2026. Verify current availability in myMetaCentrum before requesting generic `scratch_shared` on other nodes. [Multijob scratch announcement](https://docs.metacentrum.cz/en/docs/news#introducing-multijob-scratch) · [Scratch setup and availability](https://docs.metacentrum.cz/en/docs/computing/infrastructure/scratch-storages)

Omit `-q` for ordinary jobs. PBS routes them through `default@pbs-m1.metacentrum.cz` based on requested walltime and GPU count. Use `-q queue@server` when the job needs a documented special queue and the account has access. Examples include `elixircz` for ELIXIR members, `gpu_dgx` for approved DGX access, and `uv18` for large shared-memory jobs. Check live limits and availability in myMetaCentrum or with PBS. [Queues and exception cases](https://docs.metacentrum.cz/en/docs/computing/resources/queues) · [myMetaCentrum](https://docs.metacentrum.cz/en/docs/computing/my-metacentrum)

```bash
qstat -q
qstat -Q -f q_2h@pbs-m1.metacentrum.cz
pbsnodes -v NODE_NAME
```

In the Qsub assembler, check how many machines satisfy the request. CPU vendor, CPU speed class `spec`, OS, cluster, and location can narrow the choices. Apply a constraint when the software or data placement requires it. A matching machine may still be busy or reserved. Fairshare adjusts priority using recent normalized resource use, so submission order alone cannot predict start order. If a large job is waiting, MetaCentrum advises submitting batches of smaller work after the large job starts. [PBS resources](https://docs.metacentrum.cz/en/docs/computing/resources/resources) · [Qsub assembler and matching machines](https://docs.metacentrum.cz/en/docs/computing/my-metacentrum#qsub-assembler) · [Fairshare](https://docs.metacentrum.cz/en/docs/computing/resources/fairshare)

## Open an interactive allocation

Use an interactive allocation for a short test, compilation, or an experiment that needs a terminal on a compute node. `qsub -I` waits for resources and then opens a shell on the assigned node. PBS commands can prompt for renewed Kerberos authentication. Check the frontend ticket with `klist` and renew it with `kinit` if needed. Copy outputs to storage and run `clean_scratch` before `exit`. Keep the connection open during the session. [Interactive jobs](https://docs.metacentrum.cz/en/docs/computing/run-basic-job#run-as-an-interactive-job) · [PBS commands and Kerberos](https://docs.metacentrum.cz/en/docs/computing/resources/pbs-commands)

```bash
# On the frontend
qsub -I -l select=1:ncpus=2:mem=4gb:scratch_local=10gb -l walltime=00:30:00

# After PBS opens the compute-node shell
hostname -f
cd "$SCRATCHDIR"
module avail python/
module add python
python --version
clean_scratch
exit
```

## Request and inspect GPUs

Request `ngpus` per chunk and let PBS route the job. `mem` requests host RAM. `gpu_mem` sets the minimum memory of each GPU. Use `gpu_cap=compute_80` for a minimum CUDA compute capability across architectures. Use an `sm_XY` constraint for a minimum version within one architecture. For multiple alternatives, preserve the inner quotes, for example `-l 'select=1:ngpus=1:gpu_cap="sm_75,compute_80":mem=8gb'`. Check cluster support or the assembler before pinning GPU capability or `cuda_version`. [GPU job resources](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/gpu-job) · [GPU clusters](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/clusters)

```bash
# On the frontend
qsub -I -l select=1:ncpus=4:mem=16gb:ngpus=1:gpu_mem=16gb:scratch_local=10gb \
    -l walltime=00:30:00

# Inside the GPU allocation
nvidia-smi
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-unset}"
clean_scratch
exit
```

Use the application's GPU check inside the job as well. CUDA numbers visible GPUs locally, so the first allocated device can be device `0` in the program even if its physical index differs. A GPU request reserves the devices. Configure the application or its launcher to use them. For GPU containers, pass `--nv` to Singularity and verify the image's CUDA requirements against the selected nodes. The approved DGX queue has a separate access workflow. [GPU visibility](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/gpu-job#system-variables) · [NVIDIA containers](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/nvidia) · [DGX access and usage](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/dgx)

## Match the resource request to the parallel program

For a shared-memory program, keep one chunk and set its thread count. For OpenMP, use `OMP_NUM_THREADS`. For another runtime, pass the matching application flag or environment variable. PBS reserves CPUs and enforces the allocation. The program controls how many threads it starts. [OpenMP on MetaCentrum](https://docs.metacentrum.cz/en/docs/computing/parallel-comput#openmp)

```bash
#PBS -l select=1:ncpus=4:ompthreads=4:mem=8gb:scratch_local=10gb
export OMP_NUM_THREADS="$PBS_NUM_PPN"
```

For MPI across nodes, request the intended number of ranks per chunk with `mpiprocs` and launch using the MPI implementation that built the application. This request is for two chunks with two ranks per chunk and four CPU slots total. `place=group=cluster` keeps the chunks on the same cluster. PBS may place more than one chunk on a physical node. Use `place=scatter` when chunks need distinct nodes, or `place=group=infiniband` when the job needs the site's low-latency network grouping. [MPI placement and InfiniBand](https://docs.metacentrum.cz/en/docs/computing/parallel-comput#mpi) · [PBS MPI resources](https://docs.metacentrum.cz/en/docs/computing/resources/resources#mpi-processes)

```bash
#PBS -l select=2:ncpus=2:mpiprocs=2:mem=4gb:scratch_local=1gb
#PBS -l place=group=cluster
#PBS -l walltime=01:00:00

# After loading the MPI module, use the common /storage work directory
cd "$PBS_O_WORKDIR"
cat "$PBS_NODEFILE"
export OMP_NUM_THREADS=1
mpirun ./my_mpi_program
```

For a hybrid program, budget cores for both ranks and threads. For six CPU slots in a chunk, two ranks with three threads each fit. Set `mpiprocs=2`, `ompthreads=3`, and `OMP_NUM_THREADS=3` for that layout. Keep the executable and shared inputs on a path every participating node can see, such as a project directory under `/storage`. Open a job-specific shared directory there if the program needs common intermediate files. [MPI and OpenMP interaction](https://docs.metacentrum.cz/en/docs/computing/parallel-comput#mpi-and-openmp-interaction) · [Frontend and storage paths](https://docs.metacentrum.cz/en/docs/computing/infrastructure/frontend-storage)

## Run arrays and dependent stages

Use an array for independent inputs that use the same script and resource request. This example submits three subjobs that count lines in `inputs/sample_1.txt` through `inputs/sample_3.txt`. Save the script as `count_array.pbs` and create `results` before submission. The PBS request applies to each subjob. Use the array index when selecting inputs and a job-specific name for outputs. [Job arrays](https://docs.metacentrum.cz/en/docs/computing/jobs/job-arrays) · [Array resource and output example](https://docs.metacentrum.cz/en/docs/computing/run-basic-job#example-4-many-similar-jobs-job-array)

```bash
#!/bin/bash
#PBS -N pbs_count_array
#PBS -l select=1:ncpus=1:mem=1gb:scratch_local=1gb
#PBS -l walltime=00:10:00

set -eu
: "${PBS_O_WORKDIR:?}" "${SCRATCHDIR:?}" "${PBS_ARRAY_INDEX:?}" "${PBS_JOBID:?}"
cp "$PBS_O_WORKDIR/inputs/sample_${PBS_ARRAY_INDEX}.txt" "$SCRATCHDIR/input.txt"
cd "$SCRATCHDIR"
awk 'END {print NR}' input.txt > line_count.txt
cp line_count.txt "$PBS_O_WORKDIR/results/$PBS_JOBID.count"
clean_scratch
```

```bash
mkdir -p results
array_id=$(qsub -J 1-3 count_array.pbs) && printf '%s\n' "$array_id"
qstat -t "$array_id"
qstat -xf "$array_id" | grep array_state_count
```

An array ID contains `[]` and each subjob ID contains its index. Quote these IDs to avoid shell glob expansion. A range can include a step, as in `-J 2-7:2` for indices 2, 4, and 6. Use a dependency when one batch stage consumes another batch stage's output. `afterok` releases the downstream job after the upstream job exits with status zero. Make the upstream script exit nonzero on processing or copy-back failures. [Job arrays](https://docs.metacentrum.cz/en/docs/computing/jobs/job-arrays) · [Job dependencies](https://docs.metacentrum.cz/en/docs/computing/advanced#job-dependencies)

```bash
# Supply two prepared batch scripts
if first_job_id=$(qsub stage1.pbs); then
    qsub -W "depend=afterok:$first_job_id" stage2.pbs
fi
```

## Inspect state, usage, and logs

Keep the full job ID, including its PBS server suffix. Use `qstat` for current jobs and add `-x` to include recently finished or moved records. `Q` is queued, `R` running, `H` held, `W` waiting, `S` suspended, and `E` exiting. `F` means finished, `X` means a finished subjob, and `M` means moved. Check `Exit_status` and the result files to determine whether a finished batch job succeeded. [Job tracking](https://docs.metacentrum.cz/en/docs/computing/jobs/job-tracking) · [Finished and moved jobs](https://docs.metacentrum.cz/en/docs/computing/jobs/finished-jobs)

```bash
qstat -u "$USER"                 # current jobs
qstat -x -u "$USER"              # includes history for the past 24 hours
qstat -f "$job_id"               # attributes of a current job
qstat -xf "$job_id"              # attributes including recent history
qstat -xf "$job_id" | grep -E 'Resource_List|resources_used|Exit_status'
```

Compare CPU time `resources_used.cput` with elapsed time `resources_used.walltime`, requested CPU slots, and `resources_used.mem`. In myMetaCentrum, open **Jobs** to compare reservation, usage, and efficiency for an individual job. Open the **Personal View** user detail for yearly usage and fairshare ranking. For a running GPU job, use `qstat -fw "$job_id" | grep 'resources_used.gpu'`. MetaCentrum sums `gpupercent` and `gpumemmaxpercent` across cards, so values above 100% can be normal for multiple GPUs. Despite its name, `gpupowerusage` is energy in Wh. [Resource accounting and efficiency](https://docs.metacentrum.cz/en/docs/computing/my-metacentrum) · [GPU usage fields](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/gpu-job#gpu-usage-data)

For a running job, obtain the assigned host from `qstat -f "$job_id" | grep exec_host2`. When permitted, connect to that host from the frontend and inspect the job's own `/var/spool/pbs/spool/FULL_JOB_ID.OU` and `.ER` files. For a finished job, read its `.o<number>` and `.e<number>` in the submission directory first. To choose another destination, use `qsub -o /absolute/path/job.out -e /absolute/path/job.err job.pbs`. Use unique paths for concurrent jobs. `-j oe` merges standard error into standard output. [Running job logs](https://docs.metacentrum.cz/en/docs/computing/jobs/job-tracking#output-of-running-jobs) · [Output settings and PBS cheatsheet](https://docs.metacentrum.cz/img/meta/tutorials/PBS_cheatsheet.pdf)

For a batch job outside the `qstat -x` window, run `pbs-get-job-history "$job_id"` from a frontend. When the record is available, the command writes a directory named by job ID with the submitted script, standard output, standard error, and technical logs. Retrieve result data from regular storage or still-available scratch. [Historical batch records](https://docs.metacentrum.cz/en/docs/computing/jobs/finished-jobs#older)

Use `#PBS -m ae` for abort and termination mail, add `b` for start mail, and use `-M` for a specific address. MetaCentrum can aggregate abort and end notifications in 30-minute intervals. Use `qstat` for the current state. [Job-related emails](https://docs.metacentrum.cz/en/docs/computing/jobs/email-notif)

## Diagnose a failed or delayed job

| Symptom | First check |
| --- | --- |
| Long wait in `Q` | Run `qstat -f "$job_id"`. Read the request, queue, and scheduler comment when present. Check the assembler for matching nodes and the queue for limits. [Queues](https://docs.metacentrum.cz/en/docs/computing/resources/queues) · [Fairshare](https://docs.metacentrum.cz/en/docs/computing/resources/fairshare) |
| Batch job finished with missing results | Read stderr, verify the paths and permissions of inputs, and check the copy-back step. Compare `Exit_status` and usage against the limits. [Troubleshooting](https://docs.metacentrum.cz/en/docs/computing/run-basic-job#troubleshooting-basics) |
| `Cgroup memsw limit exceeded` | Check RAM use across the job's processes, including workers. Increase `mem` or reduce what runs concurrently. [Memory error FAQ](https://docs.metacentrum.cz/en/docs/support/faqs-content/cgroup-memsw-limit-exceeded) |
| `No space left on device` or quota error | Identify the filesystem on the failed path. Check requested scratch space, persistent storage quotas, or `check-local-quota` on the affected node for `/tmp` and PBS spool use. Set `TMPDIR="$SCRATCHDIR"` for tools that honor it. Redirect large application logs to a file in scratch and persist the logs you need. [Disk error FAQ](https://docs.metacentrum.cz/en/docs/support/faqs-content/no-space-left) · [Utilities](https://docs.metacentrum.cz/en/docs/software/utilities) |
| `command not found` | Discover the module with `module avail`, load it inside the job, and verify with `module list` and `command -v`. [Modules](https://docs.metacentrum.cz/en/docs/software/modules) |
| CRLF, `^M`, or `script contains cr, lf` | Check with `file job.pbs`, convert with `dos2unix job.pbs`, and recheck with `bash -n job.pbs`. [Line ending FAQ](https://docs.metacentrum.cz/en/docs/support/faqs-content/os-dependent-endlines) |
| Kerberos prompt or missing credentials | Check `klist` on the frontend and use `kinit` to renew the ticket. [PBS command authentication](https://docs.metacentrum.cz/en/docs/computing/resources/pbs-commands#pbs-commands-check-for-kerberos-ticket) |

Common MetaCentrum exit statuses include `-25` for exceeding CPUs, `-27` for exceeding memory, `-29` for exceeding walltime, and `-23` for missing Kerberos credentials. Check the job output with the code. A batch application's error may also be reported as its own positive process exit status. [Exit status interpretation](https://docs.metacentrum.cz/en/docs/computing/advanced#exit-status-interpretation)

If useful files remain in scratch after failure, try `go_to_scratch "$job_id"` from the frontend within 24 hours. Copy useful files to regular storage promptly. A cleanup trap may already have removed them, and PBS may escalate from `SIGTERM` to `SIGKILL` before a large final transfer finishes. Write periodic checkpoints to storage when a long job must be restartable. [Access job scratch](https://docs.metacentrum.cz/en/docs/software/utilities) · [Cleanup trap caveats](https://docs.metacentrum.cz/en/docs/computing/jobs/trap-command#caveats)

## Change or cancel an existing job

Run only the command that matches the intended change. Supply a complete replacement `select` value to `qalter` for a queued job, including unchanged fields. A queued job's adjusted walltime must fit its current queue. Use `qextend` for a running individual job. The argument is additional walltime. MetaCentrum documents a rolling 30-day quota of 20 extensions and 1,440 CPU-hours of extensions. Contact support for an array extension. [Modify queued job attributes](https://docs.metacentrum.cz/en/docs/computing/jobs/modify-job-attributes) · [Extend a running job](https://docs.metacentrum.cz/en/docs/computing/jobs/extend-walltime)

```bash
qalter -l select=1:ncpus=2:mem=8gb:scratch_local=10gb "$job_id"
qalter -l walltime=01:30:00 "$job_id"
qextend info
qextend "$job_id" 01:00:00
```

`qmove` changes the queue and is appropriate only when the target queue accepts the job. A cross-server move requires a queued, held, or waiting job with no running subjobs. `qdel "$job_id"` cancels a queued or running job. Use `qdel -W force "$job_id"` for a stuck job after ordinary cancellation fails. For unresolved failures, send MetaCentrum support your username, full job ID, and relevant error text. [PBS commands](https://docs.metacentrum.cz/en/docs/computing/resources/pbs-commands) · [MetaCentrum user support](https://docs.metacentrum.cz/en/docs/support)
