# MetaCentrum software and services

Use Grid modules or containers for software inside a PBS job, OnDemand for browser access to the Grid, JupyterHub for managed notebook environments, Galaxy for web-based analysis workflows, OpenStack for virtual machines, and Kubernetes for container deployments. The welcome page links each service to the team that documents it. [MetaCentrum service overview](https://docs.metacentrum.cz/en/docs/welcome)

The commands below are reference examples. Confirm installed versions and runtime options on the host where the job will run. Replace paths and package names with your own where indicated. This guide was checked against the public English docs and their source, without a signed-in Grid or service session.

## Find and load Grid software

Start with the alphabetical catalog. It distinguishes CLI modules, prepared Singularity images, installed Mamba environments, OnDemand apps and CERIT-SC Kubernetes apps. The live module tree is the source to check for a version on the host. The site also groups selected guides under **Software → Software sorted by field**. [Software catalog](https://docs.metacentrum.cz/en/docs/software/alphabet) · [Software search](https://docs.metacentrum.cz/en/docs/software/search-soft)

| Command | What it shows or changes |
| --- | --- |
| `module avail`, `module avail -t` | Browse the software exposed by the current module tree. The second form gives terse output. |
| `module avail python`, `module avail python/` | Find matching names, then list versions under the precise name. The trailing slash matters. |
| `module avail '*intel*'`, `module avail 'r-*'` | Search by wildcard. Quotes keep Bash from expanding the pattern against local filenames. |
| `module load python`, `module add python` | Load the configured default. To pin a release, pass the full `name/version` from the version listing. |
| `module list`, `module display python`, `printf '%s\n' "$MODULEPATH"` | Inspect loaded modules, a modulefile's environment changes, or the directories searched for modulefiles. |
| `module unload python` | Unload the selected module. `module del` and `module rm` are aliases documented by MetaCentrum. |
| `module purge && module add metabase/1` | Clear the environment when needed and restore the site module that exposes utilities such as `qextend` and `clean_scratch`. |

Search ignores case. Loading uses the exact case of the module name. Load the selected versions in the job script as well. A modulefile can change `PATH`, `LD_LIBRARY_PATH` and other variables, and load dependencies. Use separate Bash subshells for steps that need conflicting environments. [Module commands and scope](https://docs.metacentrum.cz/en/docs/software/modules) · [Software-list FAQ](https://docs.metacentrum.cz/en/docs/support/faqs-content/list-all-sw)

```bash
(
  module load python || exit 1
  python --version
)
(
  module load r || exit 1
  R --version
)
```

Applications that require individual license acceptance restrict access through a matching `lic_*` group. The license page links to Perun registration for each covered product. Check the application guide as well. For example, the MATLAB guide uses the PBS resource `-l matlab=1` for standard use with current MATLAB modules and documents different rules for earlier releases and institution-specific licenses. [Licensed software](https://docs.metacentrum.cz/en/docs/software/licenses) · [MATLAB licenses and execution](https://docs.metacentrum.cz/en/docs/software/sw-list/matlab)

The central public-database directory is `/storage/projects-du-praha/Bio_databases`. Some application-specific databases live inside their application installation. Users can ask support to refresh or add a shared dataset. [Large local databases](https://docs.metacentrum.cz/en/docs/software/databases)

### Site utilities

- `go_to_scratch JOB_ID` opens the job's scratch directory on the assigned node. The utility guide gives a 24-hour lookup window after the job ends and separately describes how to reach a surviving job directory over SSH. [Go to scratch](https://docs.metacentrum.cz/en/docs/software/utilities#go-to-scratch)
- `check-local-quota` runs on the affected node and identifies files counted against the local filesystem quota, such as large temporary files and PBS output in `/var/spool`. It addresses a different filesystem from shared home storage. [Check local quota](https://docs.metacentrum.cz/en/docs/software/utilities#check-local-quota)

### Selected application guides

The field menu has six groups. Individual guides may contain older versions, examples from pre-Bookworm nodes, or different recipes by installation type. Check the current module listing and any license or hardware conditions before using a recipe. [Software overview](https://docs.metacentrum.cz/en/docs/software) · [All software](https://docs.metacentrum.cz/en/docs/software/alphabet)

| Topic | MetaCentrum guides |
| --- | --- |
| Languages and notebooks | [Python packages](https://docs.metacentrum.cz/en/docs/software/install-software#python-packages), [R and R packages](https://docs.metacentrum.cz/en/docs/software/sw-list/r), [Julia](https://docs.metacentrum.cz/en/docs/software/sw-list/julia), [OpenJDK](https://docs.metacentrum.cz/en/docs/software/sw-list/openjdk), [Jupyter](https://docs.metacentrum.cz/en/docs/software/sw-list/jupyter) |
| Compilers and debuggers | [GCC](https://docs.metacentrum.cz/en/docs/software/sw-list/gcc), [Intel CDK](https://docs.metacentrum.cz/en/docs/software/sw-list/intelcdk), [PGI CDK](https://docs.metacentrum.cz/en/docs/software/sw-list/pgicdk), [Allinea DDT](https://docs.metacentrum.cz/en/docs/software/sw-list/allineaddt), [TotalView](https://docs.metacentrum.cz/en/docs/software/sw-list/totalview), [RStudio](https://docs.metacentrum.cz/en/docs/software/sw-list/rstudio) |
| Mathematics | [MATLAB](https://docs.metacentrum.cz/en/docs/software/sw-list/matlab), [Maple](https://docs.metacentrum.cz/en/docs/software/sw-list/maple), [Mathematica](https://docs.metacentrum.cz/en/docs/software/sw-list/mathematica), [CPLEX](https://docs.metacentrum.cz/en/docs/software/sw-list/cplex) |
| Mechanics | [ANSYS](https://docs.metacentrum.cz/en/docs/software/sw-list/ansys), [OpenFOAM](https://docs.metacentrum.cz/en/docs/software/sw-list/openfoam) |
| Chemistry and materials | [Amber](https://docs.metacentrum.cz/en/docs/software/sw-list/amber), [Gaussian](https://docs.metacentrum.cz/en/docs/software/sw-list/gaussian), [GROMACS module listing](https://docs.metacentrum.cz/en/docs/software/alphabet#installed-as-a-module), [Turbomole](https://docs.metacentrum.cz/en/docs/software/sw-list/turbomole), [VASP](https://docs.metacentrum.cz/en/docs/software/sw-list/vasp), [VMD](https://docs.metacentrum.cz/en/docs/software/sw-list/vmd) |
| Genomics and proteomics | [Geneious](https://docs.metacentrum.cz/en/docs/software/sw-list/geneious), [CLC Genomics Workbench](https://docs.metacentrum.cz/en/docs/software/sw-list/clcgenomicswb), [OpenMS](https://docs.metacentrum.cz/en/docs/software/sw-list/openms), [Galaxy](https://docs.metacentrum.cz/en/docs/graphical/usegalaxy) |
| Workflow tools | [Nextflow](https://docs.metacentrum.cz/en/docs/software/sw-list/nextflow) covers Grid and upstream Kubernetes. [Snakemake](https://docs.metacentrum.cz/en/docs/software/sw-list/snakemake) covers a separate environment and scratch for intermediates. [GNU Parallel](https://docs.metacentrum.cz/en/docs/software/sw-list/parallel) covers dispatching independent commands. |
| GPU stack and frameworks | [CUDA](https://docs.metacentrum.cz/en/docs/software/sw-list/cuda), [cuDNN](https://docs.metacentrum.cz/en/docs/software/sw-list/cudnn), [GPU jobs](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/gpu-job), [NVIDIA NGC images](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/nvidia) |

## Install user software

For installs that take about five minutes or longer, the guide uses an interactive job with scratch. Install reusable files on a durable home storage and direct build or download temporary files to scratch. The installation guide gives the default `/tmp` quota as 1 GB. If a location under `/storage` is unavailable, software hosted there is unavailable too. System-wide installations go through `meta@cesnet.cz`. Send the name, version and source URL plus documentation, install instructions, a test case and dependency details when available. [Installation options](https://docs.metacentrum.cz/en/docs/software/install-software)

```bash
# Submit from a frontend.
qsub -I -l select=1:ncpus=1:mem=4gb:scratch_local=10gb -l walltime=02:00:00

# After the interactive allocation starts.
mkdir -p "$SCRATCHDIR/tmp"
export TMPDIR="$SCRATCHDIR/tmp"
```

### Python with pip

The installation docs describe a per-user package directory and using the same Python release series when installing and running. Bind pip to the executable you intend to run. Check `python -m pip --version` before installing. The example uses NumPy as a replaceable package. Set `install_home` to a home storage available to both the installation and later jobs. Use a project environment such as Mamba if the chosen interpreter blocks user installs or has no compatible pip. [Python installation](https://docs.metacentrum.cz/en/docs/software/install-software#python-packages) · [MetaCentrum Mamba](https://docs.metacentrum.cz/en/docs/software/sw-list/mambaforge)

```bash
install_home="/storage/brno2/home/$USER"
module load python
export PYTHONUSERBASE="$install_home/python-user"
export PATH="$PYTHONUSERBASE/bin:$PATH"
python -m pip --version
python -m pip install --user numpy
python -c 'import numpy; print(numpy.__version__)'
```

In the job, load the same Python module version used for installation and set the same `PYTHONUSERBASE`. Prepend its `bin` directory to `PATH` if you need package executables. Use `python -m site --user-site` to see the user package directory. The old Python module bundles have their own compiler and Python-version dependencies. [Python installation and reuse](https://docs.metacentrum.cz/en/docs/software/install-software#python-packages) · [Python module bundles](https://docs.metacentrum.cz/en/docs/software/sw-list/python-modules)

### Mamba and Conda environments

MetaCentrum recommends the `mambaforge` module for new environments. Load it and run `mamba env list` to check prepared environments first. Prefer a fresh shell or subshell when you switch between traditional application modules and a Mamba environment. Mixing them in one shell can introduce conflicting executables or libraries. [Mamba usage](https://docs.metacentrum.cz/en/docs/software/sw-list/mambaforge) · [Conda/Mamba modules](https://docs.metacentrum.cz/en/docs/software/sw-list/conda-modules)

```bash
module load mambaforge
mamba env list

env_dir="/storage/brno2/home/$USER/environments/analysis"
mamba create --prefix "$env_dir" -c conda-forge python numpy
mamba activate "$env_dir"
python -c 'import numpy; print(numpy.__version__)'
mamba deactivate
```

In a batch job, load `mambaforge` and activate the existing environment by absolute path. For a job that needs the environment on node-local scratch, the documented clone form is `mamba create -p "$SCRATCHDIR/analysis" --clone "$env_dir"`. Activate the scratch copy after it finishes. [Conda/Mamba package installation and scratch cloning](https://docs.metacentrum.cz/en/docs/software/install-software#condamamba-packages)

### R and other installations

Start with `module avail r/` for the interpreter and `module avail 'r-*'` for centrally installed add-ons. After loading R, `installed.packages()` lists libraries visible to that process. For project packages, use a durable user library and point the batch job at the same library with `R_LIBS_USER`. Use a separate library directory when changing the interpreter version if the packages have compiled extensions. [R package discovery](https://docs.metacentrum.cz/en/docs/software/sw-list/r) · [Local R packages](https://docs.metacentrum.cz/en/docs/software/install-software#r-packages)

```bash
module load r
export R_LIBS_USER="/storage/brno2/home/$USER/Rpackages"
mkdir -p "$R_LIBS_USER"
R
```

```r
install.packages("jsonlite", lib = Sys.getenv("R_LIBS_USER"), repos = "https://cloud.r-project.org")
library("jsonlite")
```

| Installation type | MetaCentrum workflow |
| --- | --- |
| Julia | Discover releases with `module avail julia/`, load Julia, and manage packages using `import Pkg`, `Pkg.status()` and `Pkg.add("PACKAGE")`. The app guide shows setting `JULIA_DEPOT_PATH` and `JULIA_PROJECT` to durable locations and configuring job threads. [Julia](https://docs.metacentrum.cz/en/docs/software/sw-list/julia) |
| Binary archives | Extract a prebuilt archive with the tool for its format, for example `tar -xf package.tar.gz` or `unzip package.zip`. Run the executable by its full path or add its directory to `PATH`. [Binaries](https://docs.metacentrum.cz/en/docs/software/install-software#binaries) |
| Debian packages | Use `apt search PACKAGE`, `apt-get download PACKAGE`, then `dpkg -x FILE.deb DIRECTORY` to unpack without root. Point `PATH` and `LD_LIBRARY_PATH` at the actual binary and library directories inside the extracted tree. [Debian packages](https://docs.metacentrum.cz/en/docs/software/install-software#debian-packages) |
| Perl modules | Check `perldoc perllocal` or `instmodsh`; use `cpanm -L DIRECTORY MODULE` for a private installation, then set the relevant `PATH` and `PERL5LIB`. [Perl modules](https://docs.metacentrum.cz/en/docs/software/install-software#perl-modules) |
| C, C++ and Fortran | Check `./configure --help` or the CMake options for the package and configure a writable install prefix. The guide covers compiler selection, build and link flags, MPI libraries, CUDA variants and avoiding build-node-specific optimization for portable binaries. [Compile from source](https://docs.metacentrum.cz/en/docs/software/install-software#compile-from-source-c-c-fortran) |

## Containers on the Grid

The Grid guide uses the `singularity` command for SIF images and supports importing Docker/OCI images without the Docker daemon. Discover ready-made images with `ls /cvmfs/singularity.metacentrum.cz/`. Run substantial container work inside a Grid allocation. The site directs users needing a persistent container service to Kubernetes. [Grid containers](https://docs.metacentrum.cz/en/docs/software/containers) · [Kubernetes](https://docs.metacentrum.cz/en/docs/kubernetes)

| Command or parameter | Use |
| --- | --- |
| `singularity exec my_image.sif python --version` | Run one command in a local image whose container has Python. |
| `singularity shell my_image.sif` | Work interactively in the container. |
| `singularity run my_image.sif` | Run the image's configured entry point. |
| `singularity exec -B "$SCRATCHDIR:/work" my_image.sif ls /work` | Mount allocated host scratch at `/work` inside the container. |
| `singularity pull ubuntu.sif docker://ubuntu:24.04` | Convert and save a registry image locally. The guide also shows `singularity build` and `exec` with a `docker://` URI. |
| `qsub -v PBS_SINGULARITY_IMAGE=/path/to/image.sif job.sh` | Ask PBS to start the job in the image. A `#PBS -v PBS_SINGULARITY_IMAGE=…` directive is also supported. PBS binds its spool and configuration paths in this mode. |
| `singularity exec --nv my_image.sif nvidia-smi` | Expose NVIDIA devices and host libraries to a container in a GPU job. Use a compatible image and request GPUs in PBS. |

For pulls and builds, account for space in the image destination, temporary directory and cache. The MetaCentrum guide says Grid jobs with `SCRATCHDIR` set automatically receive scratch settings for `SINGULARITY_TMPDIR` and `SINGULARITY_CACHEDIR`. For a custom build that needs fakeroot, the guide documents `builder.metacentrum.cz` and access by request to the `builders` group. Perform fakeroot builds on scratch. The same guide has separate recipes for sandbox builds, definition files and MPI jobs with shared scratch. [Container variables and advanced use](https://docs.metacentrum.cz/en/docs/software/containers) · [GPU container recipes](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/nvidia)

## Work interactively in a browser

| What you need | Service |
| --- | --- |
| PBS desktop, JupyterLab, RStudio, browser shell, file access or batch-job composition | Open OnDemand. Use your academic sign-in, or the e-INFRA CZ password option. [Portal](https://ondemand.metacentrum.cz/) · [OnDemand guide](https://docs.metacentrum.cz/en/docs/graphical/ondemand) |
| Live Grid jobs, queues, machines, storage quotas or a command assembled from resource selections | myMetaCentrum. Its Qsub assembler produces both a shell command and `#PBS` directives. [Portal](https://my.metacentrum.cz/) · [myMetaCentrum guide](https://docs.metacentrum.cz/en/docs/computing/my-metacentrum) |
| Prepared notebook environments or a notebook environment from a Git repository | CERIT-SC JupyterHub or BinderHub. OnDemand Jupyter instead runs as a PBS job. The former standalone Cloud notebook instance has been retired. [Jupyter choices](https://docs.metacentrum.cz/en/docs/software/sw-list/jupyter) · [JupyterHub guide](https://docs.cerit.io/en/docs/web-apps/jupyterhub) |
| Analysis tools and provenance without a shell | Czech Galaxy. The docs describe roles for Tools, the analysis panel and Histories, and how to link e-INFRA CZ and Life Science identities. [Portal](https://usegalaxy.cz/) · [Czech Galaxy guide](https://docs.metacentrum.cz/en/docs/graphical/usegalaxy) |
| Molecular dynamics experiment tracking | MDDash is a managed browser environment for GROMACS and AMBER, with Kubernetes jobs for simulations. The docs describe its access-on-request test service and the steps for setup, tuning, viewing results and publishing to MDRepo. [MDDash guide](https://docs.metacentrum.cz/en/docs/graphical/mddash) |

### OnDemand navigation

- **Files** browses Grid storage and can open a terminal in the displayed directory. The default **Home Directory** link points to `brno2`. Other homes and project storages have their own links. [Files](https://docs.metacentrum.cz/en/docs/graphical/ondemand#files)
- **Jobs → Active Jobs** shows PBS jobs including jobs submitted at the CLI. **Job Composer** makes a PBS job from a template and keeps its script and outputs in a staging directory under `~/ondemand/data/sys/myjobs/projects/default/`. Saved Job Composer entries and templates depend on the nearby `production.sqlite3` file. [Jobs and composer](https://docs.metacentrum.cz/en/docs/graphical/ondemand#jobs)
- **Clusters → Shell access** opens a frontend session. **Interactive Apps** starts desktops or browser servers with requested walltime, CPU, memory, GPUs and scratch. Use the same storage location for persistent inputs across sessions. RStudio defaults to `brno2` and the launch form offers other locations. [Clusters and apps](https://docs.metacentrum.cz/en/docs/graphical/ondemand#clusters)
- **My Interactive Sessions** can reopen a running desktop or app during its allocation. A view-only link is available for sharing a desktop view. For expired Kerberos credentials and the `Key has expired` error, use **Help → Restart Web Server**. [Sessions and ticket renewal](https://docs.metacentrum.cz/en/docs/graphical/ondemand#my-interactive-sessions)
- **Develop → My Sandbox Apps (Development)** finds Git repositories with a commit under `~/ondemand/dev/`. The guide covers the manifest, a Python WSGI tutorial, Ruby and Node.js entry points, the first-run initialization and logs at `~/ondemand/logs/nginx/error.log`. Passenger code runs in the per-user server. Submit expensive computation to PBS. [Develop an OnDemand app](https://docs.metacentrum.cz/en/docs/graphical/ondemand-app-development)

### Grid desktops and remote development

Inside a `qsub -I` allocation, `module add gui` followed by `gui start` prints connection details. Open the generated browser link or connect through an SSH-tunneled VNC client using the host, port and temporary VNC password shown for that session. `gui start -g 1600x900` sets geometry, `gui info` lists sessions on the node, `gui traverse` searches nodes, and `gui stop :DISPLAY` ends a session when given the actual display ID. The guide also documents `gui -f start` for a reconnectable desktop submitted in a batch job. [Grid graphical access](https://docs.metacentrum.cz/en/docs/software/graphical-access)

For a single X11 app, the guide uses a local X server, `ssh -X` to the frontend, then `qsub -X -I` before starting the application. For VS Code Remote Development, the documented SSH-server setup runs within an allocated compute job and uses scratch for its working files. The VS Code server and compute workloads can exhaust resources on shared frontends. [X11 forwarding](https://docs.metacentrum.cz/en/docs/software/graphical-access#x-window) · [VS Code on a compute node](https://docs.metacentrum.cz/en/docs/tutorials/vscode-devel)

## Cloud platforms and related services

| Service | Where to continue |
| --- | --- |
| OpenStack IaaS | Use the separate e-INFRA CZ Cloud documentation for VM access, images, networks, volumes and deployment instructions. It distinguishes Brno G2, Ostrava G2 and the Oliver multisite cloud. Confirm the required project and site in that documentation. [MetaCentrum Cloud page](https://docs.metacentrum.cz/en/docs/cloud) · [Cloud documentation](https://docs.platforms.cloud.e-infra.cz/en/docs/overview) |
| CERIT-SC Kubernetes | Use Rancher for cluster and application management, or download a kubeconfig and use `kubectl`. CERIT-SC documents projects and quotas, namespace and storage setup, container deployment, workflow engines and the application catalog. The Grid guide delegates Kubernetes procedures to CERIT-SC. [MetaCentrum Kubernetes page](https://docs.metacentrum.cz/en/docs/kubernetes) · [Platform starting guide](https://docs.cerit.io/en/docs/platform/overview) · [Rancher](https://docs.cerit.io/en/docs/rancher/rancher) · [Kubectl](https://docs.cerit.io/en/docs/kubernetes/kubectl) |
| AI as a Service | CERIT-SC hosts language models with browser chat and an OpenAI-compatible API for research. Use its rules, privacy guide, model catalog and API documentation for the supported workflows. MetaCentrum documentation's **Ask AI** is its documentation and troubleshooting assistant. [AI as a Service](https://docs.cerit.io/en/docs/ai-as-a-service/introduction) · [Hosted API](https://docs.cerit.io/en/docs/ai-as-a-service/ai-api) · [MetaCentrum Ask AI](https://docs.metacentrum.cz/en/docs/tutorials/chat-help) |
| ELIXIR CZ and Galaxy instances | The ELIXIR page covers eligibility, application and access to dedicated Grid resources. The Galaxy overview also links the specialized RepeatExplorer and UMSA instances. [ELIXIR access](https://docs.metacentrum.cz/en/docs/access/elixir) · [Galaxy services](https://docs.metacentrum.cz/en/docs/related/galaxy) |
| CollGS Earth-observation data | The custom-services section covers CollGS registration, Sentinel access through GSS, Landsat and ERA5, STAC catalog queries and C-SCALE notebooks. [CollGS overview](https://docs.metacentrum.cz/en/docs/related/collgs) · [STAC guide](https://docs.metacentrum.cz/en/docs/related/collgs/stac) |
| Galaxy repository integration | The usegalaxy.cz documentation links the National Repository Platform import and export walkthrough, as well as a Czech Core Metadata Model mapping reference. [Galaxy integration and references](https://docs.metacentrum.cz/en/docs/graphical/usegalaxy#references-and-use-cases) |

For a Grid setup issue, include the loaded module names, the exact error and the relevant job ID when contacting support. For practical examples, the official tutorial collection links the PBS cheatsheet, seminars, workshops and container walkthroughs. [MetaCentrum support](https://docs.metacentrum.cz/en/docs/support) · [Tutorials](https://docs.metacentrum.cz/en/docs/tutorials)
