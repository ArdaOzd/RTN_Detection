# MetaCentrum page and command catalog

Find a page by task or search for a command name. This catalog covers all 260 pages in the official English documentation export. Each row links to the live page and its pinned offline source. The descriptions identify commands, options, variables, and examples to look up in context. Some source examples show program output, configuration, older environments, or placeholders. Check the surrounding instructions for prerequisites and where the command runs.

For common operating tasks, see [PBS jobs](jobs.md), [access and storage](access-and-storage.md), or [software and services](software-and-services.md).

Search the full snapshot from the RTN checkout for a command, package name, or flag. `-C 3` shows the lines around each match.

```bash
rg -ni -C 3 -F -- 'g16-prepare' docs/metacentrum/catalog.md docs/metacentrum/upstream/content/docs
rg -ni -C 3 -F -- 'g16-prepare' docs/metacentrum/upstream/rendered/llms-full.txt
```

The [official Markdown export](upstream/rendered/llms-full.txt) groups the full content by page URL. The [per-page export list](upstream/rendered/llms.txt) and [snapshot notes](upstream/SOURCE.md) record the coverage and source revision.

- [Start here and service status](#start-here-and-service-status)
- [Accounts, log-in and policies](#accounts-log-in-and-policies)
- [PBS jobs and computing resources](#pbs-jobs-and-computing-resources)
- [Storage, transfer and sharing](#storage-transfer-and-sharing)
- [Browser and hosted services](#browser-and-hosted-services)
- [Software discovery, setup and licensing](#software-discovery-setup-and-licensing)
- [Application reference](#application-reference)
- [Support and troubleshooting](#support-and-troubleshooting)
- [Tutorials](#tutorials)
- [Related projects](#related-projects)
- [Source tables and sandbox](#source-tables-and-sandbox)

## Start here and service status

| Page | What to find | Source |
| --- | --- | --- |
| MetaCentrum Documentation | Service map, first account, and the links for choosing how to compute. | [Live](https://docs.metacentrum.cz/en/docs/welcome) · [Offline](upstream/content/docs/welcome.mdx) |
| News | Dated service changes. Check the live page for current announcements. | [Live](https://docs.metacentrum.cz/en/docs/news) · [Offline](upstream/content/docs/news.mdx) |
| Outages | Top-level historical outage post. | [Live](https://docs.metacentrum.cz/en/docs/outages) · [Offline](upstream/content/docs/outages.mdx) |

## Accounts, log-in and policies

| Page | What to find | Source |
| --- | --- | --- |
| Account | Eligibility and registration, password reset, membership renewal, and group access. | [Live](https://docs.metacentrum.cz/en/docs/access/account) · [Offline](upstream/content/docs/access/account.mdx) |
| ELIXIR | ELIXIR CZ registration, conditions, and dedicated capacity for life sciences. | [Live](https://docs.metacentrum.cz/en/docs/access/elixir) · [Offline](upstream/content/docs/access/elixir.mdx) |
| Log in | Connect to an SSH frontend or sign in to a browser service. `ssh`. | [Live](https://docs.metacentrum.cz/en/docs/access/log-in) · [Offline](upstream/content/docs/access/log-in.mdx) |
| Perun | Perun identity, account, and group management. | [Live](https://docs.metacentrum.cz/en/docs/access/perun) · [Offline](upstream/content/docs/access/perun.mdx) |
| SSH key verification | Check a changed SSH host key against published fingerprints before updating known hosts. `ssh-keygen -R`. | [Live](https://docs.metacentrum.cz/en/docs/access/security/connect-auth) · [Offline](upstream/content/docs/access/security/connect-auth.mdx) |
| Kerberos | Configure SSH ticket delegation on a client. `kinit` acquires or renews credentials and `klist` inspects them. | [Live](https://docs.metacentrum.cz/en/docs/access/security/kerberos) · [Offline](upstream/content/docs/access/security/kerberos.mdx) |
| Terms and conditions | Usage conditions, membership renewal, publications, AI services, and security. Check live wording before relying on policy or acknowledgement text. | [Live](https://docs.metacentrum.cz/en/docs/access/terms) · [Offline](upstream/content/docs/access/terms.mdx) |

## PBS jobs and computing resources

| Page | What to find | Source |
| --- | --- | --- |
| Getting started with HPC (PBS) | Walk through first login, input transfer, scratch staging, Python execution, submission, and results. `ssh`, `scp`, `rsync`, `module`, `qsub`, `qstat`. | [Live](https://docs.metacentrum.cz/en/docs/computing/run-basic-job) · [Offline](upstream/content/docs/computing/run-basic-job.mdx) |
| myMetaCentrum | Web view of jobs, usage, machines, queues, groups, cloud projects, and quotas. Includes a generated `qsub` example. | [Live](https://docs.metacentrum.cz/en/docs/computing/my-metacentrum) · [Offline](upstream/content/docs/computing/my-metacentrum.mdx) |
| Advanced guide | Interactive work, scheduling, job IDs, resource scope, dependencies, arrays, output, exit codes, and cleanup. `qsub`, `qstat`, `qdel`, `qalter`, `trap`, `clean_scratch`. | [Live](https://docs.metacentrum.cz/en/docs/computing/advanced) · [Offline](upstream/content/docs/computing/advanced.mdx) |
| Parallel computing | OpenMP threads, MPI ranks, mixed jobs, and node placement for clusters or InfiniBand. `qsub`, `mpirun`, `OMP_NUM_THREADS`, `ompthreads`, `mpiprocs`. | [Live](https://docs.metacentrum.cz/en/docs/computing/parallel-comput) · [Offline](upstream/content/docs/computing/parallel-comput.mdx) |
| GPU clusters | Inventory of GPU clusters. | [Live](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/clusters) · [Offline](upstream/content/docs/computing/gpu-comput/clusters.mdx) |
| NVIDIA DGX H100 Usage | DGX H100 access by approval, application details, and dedicated queue syntax. `qsub -q`, `ngpus`, `place=exclhost`. | [Live](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/dgx) · [Offline](upstream/content/docs/computing/gpu-comput/dgx.mdx) |
| GPU job | GPU count, memory, compute capability, architecture, CUDA version, and usage statistics. `qsub`, `qstat -fw`. | [Live](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/gpu-job) · [Offline](upstream/content/docs/computing/gpu-comput/gpu-job.mdx) |
| NVidia GPU cloud | NVIDIA NGC images via CVMFS or registry, interactive and batch use, and JupyterLab job scripts. `singularity shell --nv`, `singularity run --nv`, `qsub`. | [Live](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/nvidia) · [Offline](upstream/content/docs/computing/gpu-comput/nvidia.mdx) |
| Decommissioned storages | List of retired storages and migration destinations. | [Live](https://docs.metacentrum.cz/en/docs/computing/infrastructure/decommissioned-storages) · [Offline](upstream/content/docs/computing/infrastructure/decommissioned-storages.mdx) |
| Frontend-storage relationship | Frontend selection determines the home path. `ssh` and `pwd` examples show why switching frontends changes the visible home. | [Live](https://docs.metacentrum.cz/en/docs/computing/infrastructure/frontend-storage) · [Offline](upstream/content/docs/computing/infrastructure/frontend-storage.mdx) |
| Frontends | Frontend host list, storage associations, and host key reference. | [Live](https://docs.metacentrum.cz/en/docs/computing/infrastructure/frontends) · [Offline](upstream/content/docs/computing/infrastructure/frontends.mdx) |
| Mount storages locally | Authorized local NFSv4 on Linux and macOS, with Kerberos configuration, mount points, keytab, and ID mapping. `kinit`, `klist`, `mount_nfs`. | [Live](https://docs.metacentrum.cz/en/docs/computing/infrastructure/mount-storages) · [Offline](upstream/content/docs/computing/infrastructure/mount-storages.mdx) |
| Scratch storages | Choose node-local, SSD, RAM, shared, or multijob scratch. `scratch_local`, `scratch_ssd`, `scratch_shm`, `scratch_shared`, `multijob`, `$SCRATCHDIR`, `$SCRATCH_TYPE`. | [Live](https://docs.metacentrum.cz/en/docs/computing/infrastructure/scratch-storages) · [Offline](upstream/content/docs/computing/infrastructure/scratch-storages.mdx) |
| Specific nodes | The oven node and queue for testing. `qsub -q oven`. | [Live](https://docs.metacentrum.cz/en/docs/computing/infrastructure/specific-nodes) · [Offline](upstream/content/docs/computing/infrastructure/specific-nodes.mdx) |
| Storages | Available storage arrays, mount paths, and backup classes. | [Live](https://docs.metacentrum.cz/en/docs/computing/infrastructure/storages) · [Offline](upstream/content/docs/computing/infrastructure/storages.mdx) |
| Job-related emails | Job begin, end, abort mail and aggregation. PBS submission options `-m` and `-M`. | [Live](https://docs.metacentrum.cz/en/docs/computing/jobs/email-notif) · [Offline](upstream/content/docs/computing/jobs/email-notif.mdx) |
| Extend walltime | Request more time for a running job and query the extension budget. `qextend`, `qextend info`. | [Live](https://docs.metacentrum.cz/en/docs/computing/jobs/extend-walltime) · [Offline](upstream/content/docs/computing/jobs/extend-walltime.mdx) |
| Finished jobs | Query recent completions with `qstat -x` or older records with `pbs-get-job-history`. | [Live](https://docs.metacentrum.cz/en/docs/computing/jobs/finished-jobs) · [Offline](upstream/content/docs/computing/jobs/finished-jobs.mdx) |
| Job arrays | Submit indexed work with `qsub -J`, inspect the parent and subjobs using `qstat`, and read `PBS_ARRAY_INDEX` in a script. | [Live](https://docs.metacentrum.cz/en/docs/computing/jobs/job-arrays) · [Offline](upstream/content/docs/computing/jobs/job-arrays.mdx) |
| Job tracking | Look up scheduler states, live output, execution host, and exit status. `qstat`, `qstat -f`, `ssh`. | [Live](https://docs.metacentrum.cz/en/docs/computing/jobs/job-tracking) · [Offline](upstream/content/docs/computing/jobs/job-tracking.mdx) |
| Modify job attributes | Change resources, walltime, GPU constraints, or dependencies on queued jobs. `qalter`. | [Live](https://docs.metacentrum.cz/en/docs/computing/jobs/modify-job-attributes) · [Offline](upstream/content/docs/computing/jobs/modify-job-attributes.mdx) |
| Trap command usage | Install Bash handlers for normal exits and termination, including stage-out and scratch cleanup. `trap`, `clean_scratch`. | [Live](https://docs.metacentrum.cz/en/docs/computing/jobs/trap-command) · [Offline](upstream/content/docs/computing/jobs/trap-command.mdx) |
| Fairshare | Computation of usage and its scheduling consequences for large jobs. Code blocks contain formulas. | [Live](https://docs.metacentrum.cz/en/docs/computing/resources/fairshare) · [Offline](upstream/content/docs/computing/resources/fairshare.mdx) |
| PBS commands | PBS shortcuts for checking nodes, starting jobs, listing jobs, deleting jobs, and moving jobs. `pbsnodes`, `qsub`, `qstat`, `qdel`, `qmove`. | [Live](https://docs.metacentrum.cz/en/docs/computing/resources/pbs-commands) · [Offline](upstream/content/docs/computing/resources/pbs-commands.mdx) |
| Qsub assembler | Build submission arguments in the myMetaCentrum Qsub assembler. | [Live](https://docs.metacentrum.cz/en/docs/computing/resources/qsub-compiler) · [Offline](upstream/content/docs/computing/resources/qsub-compiler.mdx) |
| Queues | Pick queues, find limits, and inspect them by scheduler server. `qstat -q`, `qstat -Q -f`. | [Live](https://docs.metacentrum.cz/en/docs/computing/resources/queues) · [Offline](upstream/content/docs/computing/resources/queues.mdx) |
| PBS resources | PBS chunk and job resources including memory, CPU, walltime, GPU, scratch, licences, placement constraints, and output paths. `qsub -l`, `qsub -q`, and output options `-o` and `-e`. | [Live](https://docs.metacentrum.cz/en/docs/computing/resources/resources) · [Offline](upstream/content/docs/computing/resources/resources.mdx) |

## Storage, transfer and sharing

| Page | What to find | Source |
| --- | --- | --- |
| Data sharing | Unix groups, project directories, group-based job identity, dry-run, audit, and undo for ACL sharing. `chgrp`, `chmod`, `newgrp`, `umask`, `sync_with_group`, `share-dir-nfsfacl`. | [Live](https://docs.metacentrum.cz/en/docs/data/data-sharing) · [Offline](upstream/content/docs/data/data-sharing.mdx) |
| Direct access to storages | Use storage endpoints over SSH, the supported command list, and local mount options. `ssh`, `scp`, `rsync`, `ncdu2`, `s5cmd`. | [Live](https://docs.metacentrum.cz/en/docs/data/direct-access-storages) · [Offline](upstream/content/docs/data/direct-access-storages.mdx) |
| Filesender | Set up the FileSender CLI for large file transfers, then send or download a delivery. `module add`, `filesender.py`, `wget`. | [Live](https://docs.metacentrum.cz/en/docs/data/filesender) · [Offline](upstream/content/docs/data/filesender.mdx) |
| Data handling | Choose a transfer method for large datasets and archives. `scp`, `sftp`, `rsync`, `wget`, `tar`. | [Live](https://docs.metacentrum.cz/en/docs/data/large-data) · [Offline](upstream/content/docs/data/large-data.mdx) |
| Metacentrum backup policy | Backup scope for storage arrays and the lifetime of scratch. | [Live](https://docs.metacentrum.cz/en/docs/data/metacentrum-backup) · [Offline](upstream/content/docs/data/metacentrum-backup.mdx) |
| Quotas | Diagnose storage and compute node quota, inventory large directories or many files, and redirect application temporary output. `ncdu2`, `check-local-quota`, `tar`, `TMPDIR`. | [Live](https://docs.metacentrum.cz/en/docs/data/quotas) · [Offline](upstream/content/docs/data/quotas.mdx) |
| Storage Department services | Object and simple storage services and S3 access from PBS scripts. `s5cmd`, `rclone`. | [Live](https://docs.metacentrum.cz/en/docs/data/storage-department) · [Offline](upstream/content/docs/data/storage-department.mdx) |
| Types of data storage | Compare temporary and persistent storage, object storage, and the National Repository Platform. | [Live](https://docs.metacentrum.cz/en/docs/data/types-of-storage) · [Offline](upstream/content/docs/data/types-of-storage.mdx) |
| Useful commands | Transfer and archive command names with their explanations in the data-handling guide. `scp`, `wget`, `sftp`, `rsync`, `tar`. | [Live](https://docs.metacentrum.cz/en/docs/data/useful-commands) · [Offline](upstream/content/docs/data/useful-commands.mdx) |

## Browser and hosted services

| Page | What to find | Source |
| --- | --- | --- |
| Cloud | OpenStack entry point and the separate platform guide. | [Live](https://docs.metacentrum.cz/en/docs/cloud) · [Offline](upstream/content/docs/cloud.mdx) |
| Galaxy Dataset ↔ Czech Core Metadata Model Mapping | Map Galaxy dataset metadata to the Czech Core Metadata Model. Includes API endpoint references and JSON data. | [Live](https://docs.metacentrum.cz/en/docs/graphical/galaxy-ccmm-mapping) · [Offline](upstream/content/docs/graphical/galaxy-ccmm-mapping.mdx) |
| Using Galaxy in combination with NRP repositories | Import and export Galaxy workflow files and invocations using the NRP repository, with token setup in the web interface. | [Live](https://docs.metacentrum.cz/en/docs/graphical/galaxy-nrp-integration) · [Offline](upstream/content/docs/graphical/galaxy-nrp-integration.mdx) |
| MDDash | Browser workflow for GROMACS and AMBER, with notebook setup and simulations on Kubernetes. The page links to the general module and PBS guides for direct HPC use. | [Live](https://docs.metacentrum.cz/en/docs/graphical/mddash) · [Offline](upstream/content/docs/graphical/mddash.mdx) |
| OnDemand | Browser access to files, PBS jobs, shells, notebooks, graphical apps, and active sessions. | [Live](https://docs.metacentrum.cz/en/docs/graphical/ondemand) · [Offline](upstream/content/docs/graphical/ondemand.mdx) |
| OnDemand app development | Develop and launch a Python WSGI sandbox app via the OnDemand Develop menu. `mkdir`, `git init`, `git add`, `git commit`. | [Live](https://docs.metacentrum.cz/en/docs/graphical/ondemand-app-development) · [Offline](upstream/content/docs/graphical/ondemand-app-development.mdx) |
| usegalaxy.cz | Use the Czech Galaxy web application, connect identities, and find quotas, support, or repository integration examples. | [Live](https://docs.metacentrum.cz/en/docs/graphical/usegalaxy) · [Offline](upstream/content/docs/graphical/usegalaxy.mdx) |
| Kubernetes | CERIT-SC Kubernetes entry point and the separate platform guide. | [Live](https://docs.metacentrum.cz/en/docs/kubernetes) · [Offline](upstream/content/docs/kubernetes.mdx) |

## Software discovery, setup and licensing

| Page | What to find | Source |
| --- | --- | --- |
| Overview | Overview of finding, installing, and running software. | [Live](https://docs.metacentrum.cz/en/docs/software) · [Offline](upstream/content/docs/software/index.mdx) |
| All software | Entry point for available modules, container images, environments, and browser apps. | [Live](https://docs.metacentrum.cz/en/docs/software/alphabet) · [Offline](upstream/content/docs/software/alphabet.mdx) |
| How to search for software | Software and package searches by module name, version or wildcard, container catalogs, and browser service. `module avail`. | [Live](https://docs.metacentrum.cz/en/docs/software/search-soft) · [Offline](upstream/content/docs/software/search-soft.mdx) |
| Modules | Discover, load, inspect, and unload modules, including software versions and modulefiles. `module avail`, `module load`, `module list`, `module display`, `module unload`, `module purge`. | [Live](https://docs.metacentrum.cz/en/docs/software/modules) · [Offline](upstream/content/docs/software/modules.mdx) |
| Containers | Use PBS to start jobs in container images, use CVMFS, handle scratch and bind mounts, and work with registries. `singularity exec`, `singularity shell`, `singularity build`, `docker`, `qsub`, `pbsdsh`. | [Live](https://docs.metacentrum.cz/en/docs/software/containers) · [Offline](upstream/content/docs/software/containers.mdx) |
| Large local databases | Find large datasets already installed on MetaCentrum storage. | [Live](https://docs.metacentrum.cz/en/docs/software/databases) · [Offline](upstream/content/docs/software/databases.mdx) |
| Graphical access | Run a desktop/VNC session with the GUI module, find it through a browser or viewer, and stop it. `module add gui`, `gui start`, `gui info`, `gui stop`, `gui traverse`, `qsub -I`. | [Live](https://docs.metacentrum.cz/en/docs/software/graphical-access) · [Offline](upstream/content/docs/software/graphical-access.mdx) |
| How to install software | Install user software on persistent storage, stage installer temp files on scratch, and set up package environments. `qsub -I`, `pip`, `mamba`, `dpkg -x`, `cpanm`, `install.packages` in R. | [Live](https://docs.metacentrum.cz/en/docs/software/install-software) · [Offline](upstream/content/docs/software/install-software.mdx) |
| Licensed software | Licensed packages, access conditions, and per-package instructions. | [Live](https://docs.metacentrum.cz/en/docs/software/licenses) · [Offline](upstream/content/docs/software/licenses.mdx) |
| Utilities | Reach an active job's scratch directory or diagnose compute-node disk quota. `go_to_scratch`, `check-local-quota`, `ssh`. | [Live](https://docs.metacentrum.cz/en/docs/software/utilities) · [Offline](upstream/content/docs/software/utilities.mdx) |

For **GROMACS**, the pinned source has a module entry in [List of modules](upstream/content/docs/include/tab-modules.mdx) and a browser workflow in [MDDash](upstream/content/docs/graphical/mddash.mdx). The latter links to the general software modules and PBS guides for direct HPC use. Use the software search guide to find packages mentioned only in a module, image, or browser-app list.

## Application reference

Application-specific notes link to the original examples or discovery instructions. Some package entries document only a module lookup or a browser entry point.

| Application | What to find | Source |
| --- | --- | --- |
| Abinit | Electronic-structure calculations and GUI. `module avail abinit/`, `mpirun`, `abinit`, `java -jar`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/abinit) · [Offline](upstream/content/docs/software/sw-list/abinit.mdx) |
| ABySS | Parallel assembly. `module avail abyss/`, `mamba activate`, `abyss-pe`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/abyss) · [Offline](upstream/content/docs/software/sw-list/abyss.mdx) |
| Allinea DDT | Discover the Allinea debugger module. `module avail allineaDDT/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/allineaddt) · [Offline](upstream/content/docs/software/sw-list/allineaddt.mdx) |
| AlphaFold | Foldify and OnDemand entry points, database paths, and an ABCFold environment example using `mamba activate` and `python`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/alphafold) · [Offline](upstream/content/docs/software/sw-list/alphafold.mdx) |
| Amber | Molecular mechanics and dynamics. `module avail amber/`, version-specific access and licensing, serial and GPU executables. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/amber) · [Offline](upstream/content/docs/software/sw-list/amber.mdx) |
| Ansys | OnDemand and Kubernetes options, software modules, and licence checks with `lmutil lmstat`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/ansys) · [Offline](upstream/content/docs/software/sw-list/ansys.mdx) |
| Augustus | Gene prediction with writable per-job configuration. `module avail augustus/`, `AUGUSTUS_CONFIG_PATH`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/augustus) · [Offline](upstream/content/docs/software/sw-list/augustus.mdx) |
| BEAST | Phylogenetics, Java runtime and threading settings, and BEAGLE integration. `module avail beast/`, `module avail beast2/`, `beast`, `beast2`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/beast) · [Offline](upstream/content/docs/software/sw-list/beast.mdx) |
| BLAST+, BLAST | BLAST and BLAST+ programs, a local database path, and scratch staging for database use. `blastp`, `blastn`, `blastx`, `tblastn`, `tblastx`, `makeblastdb`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/blast) · [Offline](upstream/content/docs/software/sw-list/blast.mdx) |
| Busco | Assembly completeness and per-job AUGUSTUS configuration. `module avail busco/`, `AUGUSTUS_CONFIG_PATH`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/busco) · [Offline](upstream/content/docs/software/sw-list/busco.mdx) |
| BWA | Read mapping and index setup. `bwa`, `bwa-mem2 index`, `bwa-mem2 mem`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/bwa) · [Offline](upstream/content/docs/software/sw-list/bwa.mdx) |
| Canu | Discover the long-read assembly module. `module avail canu/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/canu) · [Offline](upstream/content/docs/software/sw-list/canu.mdx) |
| CLCbio Genomics Workbench | OnDemand and licensed CLC Genomics Workbench module. `module avail clcgenomicswb/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/clcgenomicswb) · [Offline](upstream/content/docs/software/sw-list/clcgenomicswb.mdx) |
| Conda/Mamba modules | Find prebuilt environments, choose Mamba or legacy Conda, and activate an environment. `module add`, `mamba env list`, `mamba activate`, `conda activate`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/conda-modules) · [Offline](upstream/content/docs/software/sw-list/conda-modules.mdx) |
| CP2K | Module and container examples for atomistic simulations, including CPU architecture and GPU selection. `singularity exec --nv`, `qsub`, `mpirun`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/cp2k) · [Offline](upstream/content/docs/software/sw-list/cp2k.mdx) |
| Cplex | Optimizer module and thread settings. `module avail cplex/`, `OMP_NUM_THREADS`, `cplex.threads` in an OPL model. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/cplex) · [Offline](upstream/content/docs/software/sw-list/cplex.mdx) |
| Cuda | CUDA modules and PBS GPU properties. `module avail cuda/`, `qsub`, `gpu_cap`, `gpu_mem`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/cuda) · [Offline](upstream/content/docs/software/sw-list/cuda.mdx) |
| CuDNN | Discover the GPU library module. `module avail cudnn/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/cudnn) · [Offline](upstream/content/docs/software/sw-list/cudnn.mdx) |
| Cufflinks | Estimate transcript abundance and perform differential analysis. `cuffquant`, `cuffdiff`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/cufflinks) · [Offline](upstream/content/docs/software/sw-list/cufflinks.mdx) |
| Debian-X | Find backward-compatibility library modules for older Debian versions. `module avail`, `module add debian10/compat`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/debian-x) · [Offline](upstream/content/docs/software/sw-list/debian-x.mdx) |
| Desmond | Discover the molecular dynamics module and GPU notes. `module avail desmond/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/desmond) · [Offline](upstream/content/docs/software/sw-list/desmond.mdx) |
| Dirac | Relativistic quantum chemistry, module discovery and a build recipe. `module avail dirac/`, `./setup`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/dirac) · [Offline](upstream/content/docs/software/sw-list/dirac.mdx) |
| Exonerate | Discover the sequence alignment module. `module avail exonerate/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/exonerate) · [Offline](upstream/content/docs/software/sw-list/exonerate.mdx) |
| Freesurfer | Neuroimaging and cortical reconstruction with a PBS script and `SUBJECTS_DIR` setting. `module avail freesurfer/`, `qsub`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/freesurfer) · [Offline](upstream/content/docs/software/sw-list/freesurfer.mdx) |
| FMRIB software library (FSL) | Discover the neuroimaging tools module. `module avail fsl/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/fsl) · [Offline](upstream/content/docs/software/sw-list/fsl.mdx) |
| Gamess | Batch quantum chemistry using PBS scratch. `module avail gamess/`, `rungms`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/gamess) · [Offline](upstream/content/docs/software/sw-list/gamess.mdx) |
| Genome Analysis Toolkit | Genome Analysis Toolkit version differences and resource settings. `gatk --help`, `gatk --list`, `HaplotypeCaller`, `java -jar`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/gatk) · [Offline](upstream/content/docs/software/sw-list/gatk.mdx) |
| Gaussian | Batch and interactive quantum chemistry, scratch, licences and Linda notes. `g09`, `g16`, `g09-prepare`, `g16-prepare`, `qsub`, `host_licenses=g16`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/gaussian) · [Offline](upstream/content/docs/software/sw-list/gaussian.mdx) |
| GCC | Discover GCC compilers. `module avail gcc/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/gcc) · [Offline](upstream/content/docs/software/sw-list/gcc.mdx) |
| Geneious | Discover the licensed desktop bioinformatics module. `module avail geneious/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/geneious) · [Offline](upstream/content/docs/software/sw-list/geneious.mdx) |
| GIbPSs | GBS and RAD sequencing analysis tools. `module avail gibpss/`, `createstdat_03.0.pl`, `data_selector_16.0.pl`, `depth_analyzer_09.0.pl`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/gibpss) · [Offline](upstream/content/docs/software/sw-list/gibpss.mdx) |
| GridMathematica | Allocate a licence and launch distributed Wolfram computation. `qsub`, `math-grid start`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/gridmathematica) · [Offline](upstream/content/docs/software/sw-list/gridmathematica.mdx) |
| Guppy | Nanopore basecalling with CPU/GPU variants. `module avail guppy/`, `guppy_basecaller`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/guppy) · [Offline](upstream/content/docs/software/sw-list/guppy.mdx) |
| Intel | Intel development kit versions and component lists. `module avail intelcdk/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/intelcdk) · [Offline](upstream/content/docs/software/sw-list/intelcdk.mdx) |
| InterPro Scan | Protein classification with temporary files on job scratch. `interproscan.sh -T`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/interproscan) · [Offline](upstream/content/docs/software/sw-list/interproscan.mdx) |
| Julia | OnDemand, compiler modules, and package paths spanning Debian versions. `module avail julia/`, `JULIA_DEPOT_PATH`, `JULIA_PKGDIR`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/julia) · [Offline](upstream/content/docs/software/sw-list/julia.mdx) |
| Jupyter notebook | Browser entry points for notebooks in OnDemand and Kubernetes. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/jupyter) · [Offline](upstream/content/docs/software/sw-list/jupyter.mdx) |
| Kraken | Taxonomic classification and shared Kraken databases. `module avail kraken/`, `module avail kraken2/`, `kraken2 --db`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/kraken) · [Offline](upstream/content/docs/software/sw-list/kraken.mdx) |
| LAMMPS | Molecular dynamics module, and help output for the executable. `module avail lammps/`, `lmp -h`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/lammps) · [Offline](upstream/content/docs/software/sw-list/lammps.mdx) |
| Mamba | Use Mamba or Conda syntax and find or activate managed environments. `module add mambaforge`, `mamba env list`, `mamba create`, `mamba activate`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/mambaforge) · [Offline](upstream/content/docs/software/sw-list/mambaforge.mdx) |
| Maple | PBS licence requests and console or interactive execution. `qsub`, `module add maple`, `maple`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/maple) · [Offline](upstream/content/docs/software/sw-list/maple.mdx) |
| Masurca | Genome assembly and thread overhead in job resource requests. `module avail masurca/`, `NUM_THREADS`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/masurca) · [Offline](upstream/content/docs/software/sw-list/masurca.mdx) |
| Mathematica | Find Mathematica and GridMathematica modules. `module avail mathematica/`, `module avail gridmathematica/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/mathematica) · [Offline](upstream/content/docs/software/sw-list/mathematica.mdx) |
| Matlab | OnDemand and Kubernetes, PBS licence requests, and licence/server checks. `module avail matlab/`, `lmstat`, `qsub`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/matlab) · [Offline](upstream/content/docs/software/sw-list/matlab.mdx) |
| Medaka | Nanopore consensus and variant calling via a Mamba environment or GPU module. `module add mambaforge`, `mamba env list`, `mamba activate`, `module add medaka`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/medaka) · [Offline](upstream/content/docs/software/sw-list/medaka.mdx) |
| MEME suite | Motif analysis and the executable inventory. `module avail meme/`, `meme`, `fimo`, `mast`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/meme) · [Offline](upstream/content/docs/software/sw-list/meme.mdx) |
| Metabase | Restore the default environment module after clearing a module stack. `module purge`, `module add metabase/1`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/metabase) · [Offline](upstream/content/docs/software/sw-list/metabase.mdx) |
| Migrate | Population sizes and migration rate estimates. `migrate-n-single`, `migrate-n`, `mpirun migrate-n-mpi`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/migrate) · [Offline](upstream/content/docs/software/sw-list/migrate.mdx) |
| Modeller | Discover the comparative protein modeling module. `module avail modeller/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/modeller) · [Offline](upstream/content/docs/software/sw-list/modeller.mdx) |
| Molden | Discover the molecular density visualization module. `module avail molden/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/molden) · [Offline](upstream/content/docs/software/sw-list/molden.mdx) |
| Molpro | Electronic-structure calculations. `module avail molpro/`, `molpro`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/molpro) · [Offline](upstream/content/docs/software/sw-list/molpro.mdx) |
| MOPAC | Discover the semiempirical quantum chemistry module. `module avail mopac/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/mopac) · [Offline](upstream/content/docs/software/sw-list/mopac.mdx) |
| Mothur | Discover the microbial ecology module. `module avail mothur/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/mothur) · [Offline](upstream/content/docs/software/sw-list/mothur.mdx) |
| MrBayes | Bayesian phylogeny, MPI, and concurrent runs. `module avail mrbayes/`, `mpirun mb`, `parallel`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/mrbayes) · [Offline](upstream/content/docs/software/sw-list/mrbayes.mdx) |
| NAMD | Parallel molecular dynamics using PBS resources and rank placement. `module avail namd/`, `mpirun`, `namd2`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/namd) · [Offline](upstream/content/docs/software/sw-list/namd.mdx) |
| Nextflow | Kubernetes, environment, and module routes for Nextflow, with a pipeline and a PBS example. `mamba activate`, `nextflow`, `qsub`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/nextflow) · [Offline](upstream/content/docs/software/sw-list/nextflow.mdx) |
| OpenCV | Computer vision libraries and a Python example. `module avail opencv/`, Python `cv2.imread`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/opencv) · [Offline](upstream/content/docs/software/sw-list/opencv.mdx) |
| OpenFoam | Computational fluid dynamics via a module or CVMFS container. `module avail openfoam/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/openfoam) · [Offline](upstream/content/docs/software/sw-list/openfoam.mdx) |
| Java | Discover Java versions and extend the classpath. `module avail openjdk/`, `CLASSPATH`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/openjdk) · [Offline](upstream/content/docs/software/sw-list/openjdk.mdx) |
| OpenMS | Discover mass spectrometry tools. `module avail openms/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/openms) · [Offline](upstream/content/docs/software/sw-list/openms.mdx) |
| Orca | Quantum chemistry and version-specific launch paths, including MPI handling and job script setup. `module avail orca/`, `orca`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/orca) · [Offline](upstream/content/docs/software/sw-list/orca.mdx) |
| GNU Parallel | Discover the GNU Parallel utility. `module avail parallel/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/parallel) · [Offline](upstream/content/docs/software/sw-list/parallel.mdx) |
| PartitionFinder | Discover phylogenetic partition/model selection software. `module avail partitionfinder/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/partitionfinder) · [Offline](upstream/content/docs/software/sw-list/partitionfinder.mdx) |
| PAUP | Discover module and alternate binary setup for phylogenetic analysis. `module avail paup/`, `wget`, `gunzip`, `chmod`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/paup) · [Offline](upstream/content/docs/software/sw-list/paup.mdx) |
| PGI CDK | PGI cluster and workstation compiler modules. `module add pgicdk/`, `module add pgiwks/` examples shown upstream. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/pgicdk) · [Offline](upstream/content/docs/software/sw-list/pgicdk.mdx) |
| Picard | Sequencing data manipulation and Java temporary directory configuration. `java -jar`, `picard`, `CreateSequenceDictionary`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/picard) · [Offline](upstream/content/docs/software/sw-list/picard.mdx) |
| Platanus | De novo assembly and helper tools. `platanus`, `minimap` module. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/platanus) · [Offline](upstream/content/docs/software/sw-list/platanus.mdx) |
| Python | Discover Python interpreter versions. `module avail python/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/python) · [Offline](upstream/content/docs/software/sw-list/python.mdx) |
| Python modules | Legacy preinstalled Python extensions and isolation between module stacks. `module avail`, `module add`, `pip3.6 list`, `cython`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/python-modules) · [Offline](upstream/content/docs/software/sw-list/python-modules.mdx) |
| Quantum Espresso | Quantum ESPRESSO for electronic structure, older and newer module names, and MPI. `mpiexec pw.x`, `generate_vdW_kernel_table.x`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/qe) · [Offline](upstream/content/docs/software/sw-list/qe.mdx) |
| QIIME | QIIME versions via modules and Mamba environments. `module avail qiime/`, `mamba env list`, `mamba activate`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/qiime) · [Offline](upstream/content/docs/software/sw-list/qiime.mdx) |
| R and R packages | Discover R and R packages, load an interpreter, and list installed packages. `module avail`, `R`, `installed.packages()` in R. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/r) · [Offline](upstream/content/docs/software/sw-list/r.mdx) |
| Repeat Explorer | Galaxy service, CVMFS image, and legacy module options for repeat analysis. `SINGULARITYENV_TMPDIR`, `module avail repeatexplorer/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/repeatexplorer) · [Offline](upstream/content/docs/software/sw-list/repeatexplorer.mdx) |
| Repeat Masker | Repeat annotation, database licensing, and interactive job example. `module avail repeatmasker/`, `RepeatMasker`, `qsub -I`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/repeatmasker) · [Offline](upstream/content/docs/software/sw-list/repeatmasker.mdx) |
| Repeat Modeler | Discover the repeat-family discovery module. `module avail repeatmodeler/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/repeatmodeler) · [Offline](upstream/content/docs/software/sw-list/repeatmodeler.mdx) |
| RevBayes | Bayesian phylogenetics in MPI or a container. `module avail revbayes/`, `mpirun`, `rb-mpi`, `rb`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/revbayes) · [Offline](upstream/content/docs/software/sw-list/revbayes.mdx) |
| Rosetta | Discover the macromolecular modeling module. `module avail rosetta/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/rosetta) · [Offline](upstream/content/docs/software/sw-list/rosetta.mdx) |
| RStudio | Open the RStudio browser app via OnDemand or Kubernetes. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/rstudio) · [Offline](upstream/content/docs/software/sw-list/rstudio.mdx) |
| Snakemake | Reproducible workflows with PBS, Mamba, and scratch. `mamba activate`, `snakemake --shadow-prefix`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/snakemake) · [Offline](upstream/content/docs/software/sw-list/snakemake.mdx) |
| SPAdes | Genome assembly and PBS thread allocation. `module avail spades/`, `qsub`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/spades) · [Offline](upstream/content/docs/software/sw-list/spades.mdx) |
| SRA Toolkit | Activate an SRA environment, download reads, and convert local files. `mamba activate`, `fastq-dump`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/sratoolkit) · [Offline](upstream/content/docs/software/sw-list/sratoolkit.mdx) |
| STAR | RNA-seq alignment and setting the thread count from PBS. `STAR`, `STAR --runThread`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/star) · [Offline](upstream/content/docs/software/sw-list/star.mdx) |
| Software entry template | Upstream authoring template for an application entry. Example headings and placeholders. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/TEMPLATE) · [Offline](upstream/content/docs/software/sw-list/TEMPLATE.mdx) |
| TensorFlow | GPU container and module options with a Python import check. `qsub -I`, `singularity`, `python`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/tensorflow) · [Offline](upstream/content/docs/software/sw-list/tensorflow.mdx) |
| TEtools | Run repeat analysis tools in a CVMFS image with scratch and bind mounts. `singularity run`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/tetools) · [Offline](upstream/content/docs/software/sw-list/tetools.mdx) |
| Tinker | Discover Tinker molecular modeling modules. `module avail tinker/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/tinker) · [Offline](upstream/content/docs/software/sw-list/tinker.mdx) |
| TmoleX | Turbomole graphical interface versions and launch. `module avail tmolex/`, `TmoleX19`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/tmolex) · [Offline](upstream/content/docs/software/sw-list/tmolex.mdx) |
| TotalView | Discover debugger versions and supported platforms. `module avail totalview/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/totalview) · [Offline](upstream/content/docs/software/sw-list/totalview.mdx) |
| Trimmomatic | Read trimming through the JAR. `module avail trimmomatic/`, `java -jar`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/trimmomatic) · [Offline](upstream/content/docs/software/sw-list/trimmomatic.mdx) |
| Turbomole | Quantum chemistry module with serial and parallel job examples. `jobex`, `PARA_ARCH`, `PARNODES`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/turbomole) · [Offline](upstream/content/docs/software/sw-list/turbomole.mdx) |
| VASP | Licence notes and legacy MPI job examples for solid-state calculations. `module avail vasp*`, `module display vasp`, `mpirun`, `vasp`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/vasp) · [Offline](upstream/content/docs/software/sw-list/vasp.mdx) |
| Velvet | Discover a short-read assembler module. `module avail velvet/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/velvet) · [Offline](upstream/content/docs/software/sw-list/velvet.mdx) |
| Autodock Vina | Discover the docking module and examine a sample configuration. `module avail vina/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/vina) · [Offline](upstream/content/docs/software/sw-list/vina.mdx) |
| VMD | OnDemand and molecular visualization modules. `module avail vmd/`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/vmd) · [Offline](upstream/content/docs/software/sw-list/vmd.mdx) |
| Wien2k | Electronic-structure jobs, host file creation, and cleanup. `wien2k_machines`, `run_lapw`, `clean_lapw`, `cancel_lapw`. | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/wien2k) · [Offline](upstream/content/docs/software/sw-list/wien2k.mdx) |

### Alternate application routes

These version and field aliases share the same source content as their application entry above.

| Alias path | Application | Source |
| --- | --- | --- |
| `software/fields/chemistry/amber` | Amber | [Live](https://docs.metacentrum.cz/en/docs/software/fields/chemistry/amber) · [Offline](upstream/content/docs/software/fields/chemistry/amber.mdx) |
| `software/fields/chemistry/gaussian` | Gaussian | [Live](https://docs.metacentrum.cz/en/docs/software/fields/chemistry/gaussian) · [Offline](upstream/content/docs/software/fields/chemistry/gaussian.mdx) |
| `software/fields/chemistry/molden` | Molden | [Live](https://docs.metacentrum.cz/en/docs/software/fields/chemistry/molden) · [Offline](upstream/content/docs/software/fields/chemistry/molden.mdx) |
| `software/fields/chemistry/molpro` | Molpro | [Live](https://docs.metacentrum.cz/en/docs/software/fields/chemistry/molpro) · [Offline](upstream/content/docs/software/fields/chemistry/molpro.mdx) |
| `software/fields/chemistry/turbomole` | Turbomole | [Live](https://docs.metacentrum.cz/en/docs/software/fields/chemistry/turbomole) · [Offline](upstream/content/docs/software/fields/chemistry/turbomole.mdx) |
| `software/fields/chemistry/vasp` | VASP | [Live](https://docs.metacentrum.cz/en/docs/software/fields/chemistry/vasp) · [Offline](upstream/content/docs/software/fields/chemistry/vasp.mdx) |
| `software/fields/chemistry/vmd` | VMD | [Live](https://docs.metacentrum.cz/en/docs/software/fields/chemistry/vmd) · [Offline](upstream/content/docs/software/fields/chemistry/vmd.mdx) |
| `software/fields/chemistry/wien2k` | Wien2k | [Live](https://docs.metacentrum.cz/en/docs/software/fields/chemistry/wien2k) · [Offline](upstream/content/docs/software/fields/chemistry/wien2k.mdx) |
| `software/fields/compilers/rstudio` | RStudio | [Live](https://docs.metacentrum.cz/en/docs/software/fields/compilers/rstudio) · [Offline](upstream/content/docs/software/fields/compilers/rstudio.mdx) |
| `software/fields/genomics/alphafold` | AlphaFold | [Live](https://docs.metacentrum.cz/en/docs/software/fields/genomics/alphafold) · [Offline](upstream/content/docs/software/fields/genomics/alphafold.mdx) |
| `software/fields/genomics/geneious` | Geneious | [Live](https://docs.metacentrum.cz/en/docs/software/fields/genomics/geneious) · [Offline](upstream/content/docs/software/fields/genomics/geneious.mdx) |
| `software/fields/languages/r` | R and R packages | [Live](https://docs.metacentrum.cz/en/docs/software/fields/languages/r) · [Offline](upstream/content/docs/software/fields/languages/r.mdx) |
| `software/fields/mathematics/maple` | Maple | [Live](https://docs.metacentrum.cz/en/docs/software/fields/mathematics/maple) · [Offline](upstream/content/docs/software/fields/mathematics/maple.mdx) |
| `software/fields/mathematics/matlab` | Matlab | [Live](https://docs.metacentrum.cz/en/docs/software/fields/mathematics/matlab) · [Offline](upstream/content/docs/software/fields/mathematics/matlab.mdx) |
| `software/fields/mechanics/ansys` | Ansys | [Live](https://docs.metacentrum.cz/en/docs/software/fields/mechanics/ansys) · [Offline](upstream/content/docs/software/fields/mechanics/ansys.mdx) |
| `software/sw-list/beast2` | BEAST | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/beast2) · [Offline](upstream/content/docs/software/sw-list/beast2.mdx) |
| `software/sw-list/blast-plus` | BLAST+, BLAST | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/blast-plus) · [Offline](upstream/content/docs/software/sw-list/blast-plus.mdx) |
| `software/sw-list/bwa-mem2` | BWA | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/bwa-mem2) · [Offline](upstream/content/docs/software/sw-list/bwa-mem2.mdx) |
| `software/sw-list/debian10` | Debian-X | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/debian10) · [Offline](upstream/content/docs/software/sw-list/debian10.mdx) |
| `software/sw-list/debian11` | Debian-X | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/debian11) · [Offline](upstream/content/docs/software/sw-list/debian11.mdx) |
| `software/sw-list/debian7` | Debian-X | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/debian7) · [Offline](upstream/content/docs/software/sw-list/debian7.mdx) |
| `software/sw-list/debian8` | Debian-X | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/debian8) · [Offline](upstream/content/docs/software/sw-list/debian8.mdx) |
| `software/sw-list/debian9` | Debian-X | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/debian9) · [Offline](upstream/content/docs/software/sw-list/debian9.mdx) |
| `software/sw-list/espresso` | Quantum Espresso | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/espresso) · [Offline](upstream/content/docs/software/sw-list/espresso.mdx) |
| `software/sw-list/g03` | Gaussian | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/g03) · [Offline](upstream/content/docs/software/sw-list/g03.mdx) |
| `software/sw-list/g09` | Gaussian | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/g09) · [Offline](upstream/content/docs/software/sw-list/g09.mdx) |
| `software/sw-list/g16` | Gaussian | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/g16) · [Offline](upstream/content/docs/software/sw-list/g16.mdx) |
| `software/sw-list/kraken2` | Kraken | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/kraken2) · [Offline](upstream/content/docs/software/sw-list/kraken2.mdx) |
| `software/sw-list/meme-suite` | MEME suite | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/meme-suite) · [Offline](upstream/content/docs/software/sw-list/meme-suite.mdx) |
| `software/sw-list/micromamba` | Mamba | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/micromamba) · [Offline](upstream/content/docs/software/sw-list/micromamba.mdx) |
| `software/sw-list/namd3.0_alpha9` | NAMD | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/namd3.0_alpha9) · [Offline](upstream/content/docs/software/sw-list/namd3.0_alpha9.mdx) |
| `software/sw-list/pgiwks` | PGI CDK | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/pgiwks) · [Offline](upstream/content/docs/software/sw-list/pgiwks.mdx) |
| `software/sw-list/python26-modules` | Python modules | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/python26-modules) · [Offline](upstream/content/docs/software/sw-list/python26-modules.mdx) |
| `software/sw-list/python27-modules` | Python modules | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/python27-modules) · [Offline](upstream/content/docs/software/sw-list/python27-modules.mdx) |
| `software/sw-list/python34-modules` | Python modules | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/python34-modules) · [Offline](upstream/content/docs/software/sw-list/python34-modules.mdx) |
| `software/sw-list/python36-modules` | Python modules | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/python36-modules) · [Offline](upstream/content/docs/software/sw-list/python36-modules.mdx) |
| `software/sw-list/qe_rism` | Quantum Espresso | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/qe_rism) · [Offline](upstream/content/docs/software/sw-list/qe_rism.mdx) |
| `software/sw-list/tinker9` | Tinker | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/tinker9) · [Offline](upstream/content/docs/software/sw-list/tinker9.mdx) |
| `software/sw-list/vasp46` | VASP | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/vasp46) · [Offline](upstream/content/docs/software/sw-list/vasp46.mdx) |
| `software/sw-list/vasp52` | VASP | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/vasp52) · [Offline](upstream/content/docs/software/sw-list/vasp52.mdx) |
| `software/sw-list/vasp53` | VASP | [Live](https://docs.metacentrum.cz/en/docs/software/sw-list/vasp53) · [Offline](upstream/content/docs/software/sw-list/vasp53.mdx) |

### Upstream field aliases with missing targets

Seven field aliases in the pinned source have missing targets. The official export has no entries for those paths. The working application references are in the table above.

| Unavailable alias under `software/fields/` | Application entry above |
| --- | --- |
| `compilers/allinea-ddt` | [Allinea DDT](upstream/content/docs/software/sw-list/allineaddt.mdx) |
| `compilers/intel` | [Intel](upstream/content/docs/software/sw-list/intelcdk.mdx) |
| `compilers/pgi-cdk` | [PGI CDK](upstream/content/docs/software/sw-list/pgicdk.mdx) |
| `compilers/total-view` | [TotalView](upstream/content/docs/software/sw-list/totalview.mdx) |
| `genomics/clcbio-genomics-wb` | [CLCbio Genomics Workbench](upstream/content/docs/software/sw-list/clcgenomicswb.mdx) |
| `languages/java` | [Java](upstream/content/docs/software/sw-list/openjdk.mdx) |
| `mathematics/wolfram-math` | [Mathematica](upstream/content/docs/software/sw-list/mathematica.mdx) |

## Support and troubleshooting

| Page | What to find | Source |
| --- | --- | --- |
| MetaCentrum user support | Support address and how to provide job, environment, and failure details. | [Live](https://docs.metacentrum.cz/en/docs/support) · [Offline](upstream/content/docs/support/index.mdx) |
| FAQs | Issue index by access, computing, data, and software. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs) · [Offline](upstream/content/docs/support/faqs.mdx) |
| Outages | Where to check service availability and upcoming outages. | [Live](https://docs.metacentrum.cz/en/docs/support/outages) · [Offline](upstream/content/docs/support/outages.mdx) |
| Contribute | How to suggest changes to the documentation or the service. | [Live](https://docs.metacentrum.cz/en/docs/support/contribute) · [Offline](upstream/content/docs/support/contribute.mdx) |
| I accidentally deleted a file in my home, can I retrieve it? | Where to ask about recovering a deleted home file. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/accident-deleted-file) · [Offline](upstream/content/docs/support/faqs-content/accident-deleted-file.mdx) |
| I get "Cgroup memsw limit exceeded" error, how to fix it? | Diagnose a PBS memory or swap limit failure and adjust the requested memory. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/cgroup-memsw-limit-exceeded) · [Offline](upstream/content/docs/support/faqs-content/cgroup-memsw-limit-exceeded.mdx) |
| I get "permission denied" when I try to clean up scratch directory | Why removing the scratch root fails and how to clean the job's own scratch contents. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/clean-scratch-perm-denied) · [Offline](upstream/content/docs/support/faqs-content/clean-scratch-perm-denied.mdx) |
| How do I disable the Message of the Day? | Toggle log-in notices per home with `touch` or `rm` on `.hushlogin`. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/disable-motd) · [Offline](upstream/content/docs/support/faqs-content/disable-motd.mdx) |
| I get "Disk quota exceeded" error during installation, how do I fix this? | Check compute-node quota and redirect installation temporary files. `check-local-quota`, `TMPDIR`. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/disk-quota-install) · [Offline](upstream/content/docs/support/faqs-content/disk-quota-install.mdx) |
| Stuck job, `qdel` command does not delete a job | Force removal of a stuck job after ordinary cancellation fails. `qdel -W force`. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/force-qdel) · [Offline](upstream/content/docs/support/faqs-content/force-qdel.mdx) |
| The frontend I am trying to log on does not respond | Check account status and service availability, and try another frontend. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/frontend-does-not-respond) · [Offline](upstream/content/docs/support/faqs-content/frontend-does-not-respond.mdx) |
| Gaussian computings fail with error message "Erroneous write. Write 8192 instead of 12288" | Set Gaussian scratch variables to a writable PBS scratch path. `GAUSS_SCRDIR`, `GAUSS_ARCHDIR`, `g03`. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/gauss-fail-err-write) · [Offline](upstream/content/docs/support/faqs-content/gauss-fail-err-write.mdx) |
| If I change input files meanwhile the job waits in queue, which version will be used in the job? | The documented `scp` workflow copies input data when the job runs, so changing queued input affects that run. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/input-files-modify-after-jobstart) · [Offline](upstream/content/docs/support/faqs-content/input-files-modify-after-jobstart.mdx) |
| Java applications require more CPUs than assigned | Adjust Java's garbage collector and background compiler threads for a PBS allocation. JVM flags, including `-XX:ParallelGCThreads`. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/java-app-wants-more-cpu) · [Offline](upstream/content/docs/support/faqs-content/java-app-wants-more-cpu.mdx) |
| Where can I find list of all installed software? | List installed software modules and show a terse list with `module avail -t`. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/list-all-sw) · [Offline](upstream/content/docs/support/faqs-content/list-all-sw.mdx) |
| Memory allocation in program Gaussian version G03.E01 does not work | Use the PBS scratch directory as the working directory when Gaussian G03.E01 reports a buffer allocation failure. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/memory-alloc-gauss-fail) · [Offline](upstream/content/docs/support/faqs-content/memory-alloc-gauss-fail.mdx) |
| Missing libraries | Identify the current Debian version and look for the matching compatibility module. `lsb_release`, `module avail`. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/missing-libraries) · [Offline](upstream/content/docs/support/faqs-content/missing-libraries.mdx) |
| I need more space on storage(s), can I get it? | Contact support about a storage quota increase. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/more-space-storage) · [Offline](upstream/content/docs/support/faqs-content/more-space-storage.mdx) |
| I cannot access storage directories despite being logged in on a frontend | Recover a missing Kerberos ticket on a frontend. `klist`, `kinit`. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/no-access-to-storages) · [Offline](upstream/content/docs/support/faqs-content/no-access-to-storages.mdx) |
| I get "No Kerberos credentials found" error after submitting the script | Troubleshoot missing Kerberos credentials when submitting a job. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/no-kerb-credenials) · [Offline](upstream/content/docs/support/faqs-content/no-kerb-credenials.mdx) |
| My job failed with something like "No space left on device / Input-output error" | Diagnose temporary files and job logs exhausting local quota. `TMPDIR`, shell redirection. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/no-space-left) · [Offline](upstream/content/docs/support/faqs-content/no-space-left.mdx) |
| qsub says "script contains cr, lf", what does this mean? | Recognize DOS line endings with `file` and convert them using `dos2unix`. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/os-dependent-endlines) · [Offline](upstream/content/docs/support/faqs-content/os-dependent-endlines.mdx) |
| My job is approaching walltime, can I prolong it? | Links to the running-job walltime extension procedure. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/prolong-walltime) · [Offline](upstream/content/docs/support/faqs-content/prolong-walltime.mdx) |
| Is there any tool to help me setup syntactically correct `qsub` command? | Links to the myMetaCentrum command builder. The page also contains incidental scratch cleanup blocks. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/qsub-assembler) · [Offline](upstream/content/docs/support/faqs-content/qsub-assembler.mdx) |
| What are the default parameters in qsub command? | Default CPU, memory, and walltime, with scratch requested separately. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/qsub-default-parameters) · [Offline](upstream/content/docs/support/faqs-content/qsub-default-parameters.mdx) |
| Are SCRATCHDIR directories backed up somewhere? | Whether a job's scratch files can be recovered after cleanup. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/scratchdir-backup) · [Offline](upstream/content/docs/support/faqs-content/scratchdir-backup.mdx) |
| How reliable/strong is the backup policy on storages? | Links to storage backup classes and policies. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/storage-backup-policy) · [Offline](upstream/content/docs/support/faqs-content/storage-backup-policy.mdx) |
| There are several version of one software, which one shall I use? | Which module version to choose when several are available. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/sw-which-version) · [Offline](upstream/content/docs/support/faqs-content/sw-which-version.mdx) |
| How to prevent other users from viewing or copying files in your home directory | Use `chmod 700` to restrict who can access a directory you own. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/unix-disk-permission) · [Offline](upstream/content/docs/support/faqs-content/unix-disk-permission.mdx) |
| Where should I keep my longterm data? | Pick storage for longer-lived data. | [Live](https://docs.metacentrum.cz/en/docs/support/faqs-content/where-keep-data) · [Offline](upstream/content/docs/support/faqs-content/where-keep-data.mdx) |

## Tutorials

| Page | What to find | Source |
| --- | --- | --- |
| Tutorials | Course materials, PBS cheat sheet, seminar recordings, and external tutorials. | [Live](https://docs.metacentrum.cz/en/docs/tutorials) · [Offline](upstream/content/docs/tutorials/index.mdx) |
| AI Chat Assistance | How to use the documentation's AI chat and local search. | [Live](https://docs.metacentrum.cz/en/docs/tutorials/chat-help) · [Offline](upstream/content/docs/tutorials/chat-help.mdx) |
| Debian 12 & new PBS server | Background on the Debian 12 and scheduler transition, including Python and libraries. | [Live](https://docs.metacentrum.cz/en/docs/tutorials/debian-12) · [Offline](upstream/content/docs/tutorials/debian-12.mdx) |
| VSCode server on MetaCentrum machines | Run VS Code on a compute node using SSH keys and proxy configuration. `ssh-keygen`, `netstat`, and `sshd` inside an allocated job. | [Live](https://docs.metacentrum.cz/en/docs/tutorials/vscode-devel) · [Offline](upstream/content/docs/tutorials/vscode-devel.mdx) |

## Related projects

| Page | What to find | Source |
| --- | --- | --- |
| About the Service | Copernicus Collaborative Ground Segment access, registration, and contact. | [Live](https://docs.metacentrum.cz/en/docs/related/collgs) · [Offline](upstream/content/docs/related/collgs/index.mdx) |
| Galaxy | Partner Galaxy service directory. | [Live](https://docs.metacentrum.cz/en/docs/related/galaxy) · [Offline](upstream/content/docs/related/galaxy/index.mdx) |
| Pressure levels | Variable reference for hourly ERA5 pressure levels. | [Live](https://docs.metacentrum.cz/en/docs/related/collgs/ERA5_reanalysis-era5-pressure-levels_variables) · [Offline](upstream/content/docs/related/collgs/ERA5_reanalysis-era5-pressure-levels_variables.mdx) |
| Single levels | Variable reference for hourly ERA5 single levels. | [Live](https://docs.metacentrum.cz/en/docs/related/collgs/ERA5_reanalysis-era5-single-levels_variables) · [Offline](upstream/content/docs/related/collgs/ERA5_reanalysis-era5-single-levels_variables.mdx) |
| C-scale appendix | Python notebook for displaying spectral bands and calculating vegetation and water indices. | [Live](https://docs.metacentrum.cz/en/docs/related/collgs/c-scale-notebooks/appendix) · [Offline](upstream/content/docs/related/collgs/c-scale-notebooks/appendix.mdx) |
| C-scale data discovery | Python notebook for discovering Sentinel-2 scenes through STAC, visualizing results, and downloading selected data. | [Live](https://docs.metacentrum.cz/en/docs/related/collgs/c-scale-notebooks/datadiscovery) · [Offline](upstream/content/docs/related/collgs/c-scale-notebooks/datadiscovery.mdx) |
| C-scale image analysis | Python notebook for masking water and vegetation and exporting images to TIFF. | [Live](https://docs.metacentrum.cz/en/docs/related/collgs/c-scale-notebooks/imageanalysis) · [Offline](upstream/content/docs/related/collgs/c-scale-notebooks/imageanalysis.mdx) |
| C-scale image processing | Python notebook for loading and clipping Sentinel imagery and drawing a map overlay. | [Live](https://docs.metacentrum.cz/en/docs/related/collgs/c-scale-notebooks/imageprocessing) · [Offline](upstream/content/docs/related/collgs/c-scale-notebooks/imageprocessing.mdx) |
| ERA5 | Redistributed ERA5 datasets, availability, STAC identifiers, download method, and licence. | [Live](https://docs.metacentrum.cz/en/docs/related/collgs/era5) · [Offline](upstream/content/docs/related/collgs/era5.mdx) |
| Landsat | Landsat dataset coverage, availability, access, and licensing. | [Live](https://docs.metacentrum.cz/en/docs/related/collgs/landsat) · [Offline](upstream/content/docs/related/collgs/landsat.mdx) |
| GSS login | Authenticate to the Copernicus catalog and refresh machine access tokens. `curl` examples and JSON response shapes. | [Live](https://docs.metacentrum.cz/en/docs/related/collgs/sentinel/gss_login) · [Offline](upstream/content/docs/related/collgs/sentinel/gss_login.mdx) |
| Access to Data | Search and download Sentinel products via the web interface or OData. Includes `curl` examples and client configuration. | [Live](https://docs.metacentrum.cz/en/docs/related/collgs/sentinel/sentinel) · [Offline](upstream/content/docs/related/collgs/sentinel/sentinel.mdx) |
| STAC Catalog | Explore catalogs, collections, items, and assets through STAC endpoints or Python using `pystac_client`. | [Live](https://docs.metacentrum.cz/en/docs/related/collgs/stac) · [Offline](upstream/content/docs/related/collgs/stac.mdx) |
| Repeat Explorer | RepeatExplorer service registration, quotas, FTP data entry, and citation. | [Live](https://docs.metacentrum.cz/en/docs/related/galaxy/repeat_explorer) · [Offline](upstream/content/docs/related/galaxy/repeat_explorer.mdx) |
| UMSA | UMSA partner Galaxy service. | [Live](https://docs.metacentrum.cz/en/docs/related/galaxy/umsa) · [Offline](upstream/content/docs/related/galaxy/umsa.mdx) |

## Source tables and sandbox

| Page | What to find | Source |
| --- | --- | --- |
| Decommisioned storages table | Source table embedded in the decommissioned storages page. | [Live](https://docs.metacentrum.cz/en/docs/include/decom-storages) · [Offline](upstream/content/docs/include/decom-storages.md) |
| Frontends table | Source table embedded in the frontend hardware guide. | [Live](https://docs.metacentrum.cz/en/docs/include/frontends) · [Offline](upstream/content/docs/include/frontends.md) |
| GPU clusters | Source table embedded in the GPU clusters guide. | [Live](https://docs.metacentrum.cz/en/docs/include/gpu-clusters) · [Offline](upstream/content/docs/include/gpu-clusters.md) |
| Storages table | Source table with storage capacities, locations, and backup classes. | [Live](https://docs.metacentrum.cz/en/docs/include/storages) · [Offline](upstream/content/docs/include/storages.md) |
| SSH to storages table | Source table of storage endpoints that accept SSH. | [Live](https://docs.metacentrum.cz/en/docs/include/storages-ssh) · [Offline](upstream/content/docs/include/storages-ssh.md) |
| Singularity images | Catalog of available Singularity container images. | [Live](https://docs.metacentrum.cz/en/docs/include/tab-images) · [Offline](upstream/content/docs/include/tab-images.mdx) |
| List of mamba envs | Catalog of prebuilt Mamba environments. | [Live](https://docs.metacentrum.cz/en/docs/include/tab-mamba-envs) · [Offline](upstream/content/docs/include/tab-mamba-envs.mdx) |
| List of modules | Alphabetical inventory of environment modules and application detail links. | [Live](https://docs.metacentrum.cz/en/docs/include/tab-modules) · [Offline](upstream/content/docs/include/tab-modules.mdx) |
| Sandbox | Upstream sandbox landing page. | [Live](https://docs.metacentrum.cz/en/docs/sandbox) · [Offline](upstream/content/docs/sandbox/index.mdx) |
| A comprehensive manual for beginners | Experimental outline on introductory use, with an `ssh` and `pwd` example. | [Live](https://docs.metacentrum.cz/en/docs/sandbox/basic-tutorial) · [Offline](upstream/content/docs/sandbox/basic-tutorial.mdx) |
| MetaCentrum Documentation | Alternative documentation landing page, accessible by direct URL and absent from the live page tree. | [Live](https://docs.metacentrum.cz/en/docs/sandbox/welcome) · [Offline](upstream/content/docs/sandbox/welcome.mdx) |
