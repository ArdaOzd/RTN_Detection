# MetaCentrum access and storage

Use the account holder's authorized session. The examples use `META_USERNAME` for their actual MetaCentrum login, `PROJECT_GROUP` for the assigned group, and `PROJECT_BUCKET` for an existing bucket they control. Replace the sample files, paths, and sizes before running any command. The first-shell examples start on the workstation. PBS directives and commands that use `SCRATCHDIR` belong in a job unless otherwise marked.

## Membership and account access

- **Register.** MetaVO provides academic computing for eligible members, students, and staff of Czech academic and noncommercial research institutions. Apply through the official form with your institutional identity. A linked status page shows the application state. Approval is manual and normally takes several working days. Foreign researchers or collaborators without a valid qualifying affiliation should contact support first. [Account](https://docs.metacentrum.cz/en/docs/access/account), [Registration form](https://metavo.metacentrum.cz/en/application/form), [Application status](https://metavo.metacentrum.cz/en/application/statecheck).
- **Renew.** The account guide gives February 2 as the annual expiration date. Use the renewal message and submit the requested activity summary. Users can apply to reactivate an expired account. The account guide gives a three-year grace period before permanent account and data deletion. Check status and the effective date in Perun. [Account](https://docs.metacentrum.cz/en/docs/access/account), [Perun](https://docs.metacentrum.cz/en/docs/access/perun).
- **Manage identity.** Perun shows account status, group memberships, and assigned resources. To reset the MetaCentrum password, open the e-INFRA profile, choose **Authentication**, then **Change password** for the `einfra` password. An institutional password belongs to the institution's identity provider. For ELIXIR-CZ research resources, apply to the dedicated group before using `elmo.elixir-czech.cz` or its restricted queue. [e-INFRA profile](https://profile.e-infra.cz), [Perun](https://docs.metacentrum.cz/en/docs/access/perun), [ELIXIR](https://docs.metacentrum.cz/en/docs/access/elixir).
- **Usage.** Keep compute workloads under the scheduler and verify the current acknowledgement wording before publishing results made with the infrastructure. Use personal credentials, follow group restrictions, and keep institutional or MetaCentrum passwords, API keys, and tickets out of scripts, transcripts, and repositories. [Rules of use](https://www.metacentrum.cz/en/about/rules/index.html), [Publications](https://metavo.metacentrum.cz/en/myaccount/pubs).

## SSH, frontends, and Kerberos

Connect over SSH and check where the selected frontend has put you. Use the frontend for job preparation, submission, monitoring, light file inspection and brief compilation. Submit an interactive or batch job for sustained compute, heavy I/O, or archiving. [Log in](https://docs.metacentrum.cz/en/docs/access/log-in), [Frontends](https://docs.metacentrum.cz/en/docs/computing/infrastructure/frontends).

```bash
# Workstation
META_USER='META_USERNAME'
ssh "$META_USER@skirit.metacentrum.cz"

# Inside the frontend
hostname -f
printf 'HOME=%s\n' "$HOME"
pwd -P
klist
```

Verify the host and key type against the published fingerprints before accepting a new host key. A mismatch or unexpected key change warrants checking the official fingerprint and outages first. After confirming an authorized rotation, `ssh-keygen -R skirit.metacentrum.cz` removes the stale local entry and lets you verify the replacement on reconnect. Keep SSH host checking enabled. [SSH key verification](https://docs.metacentrum.cz/en/docs/access/security/connect-auth), [Official fingerprints](https://metavo.metacentrum.cz/ssh_known_hosts.fp), [Outages](https://docs.metacentrum.cz/en/docs/support/outages).

| Frontend examples | Native storage root | Notes |
| --- | --- | --- |
| `skirit.metacentrum.cz`, `perian.metacentrum.cz` | `/storage/brno2` | General Grid shells |
| `skirit-lite.metacentrum.cz` | `/storage/brno2` | Job management and light editing |
| `nympha.metacentrum.cz` | `/storage/plzen1` | Plzeň |
| `tarkil.metacentrum.cz` | `/storage/praha1` | Prague |
| `zenith.metacentrum.cz` | `/storage/brno12-cerit` | Check the current storage notice before placing large datasets here |
| `charon.metacentrum.cz`, `tilia.metacentrum.cz` | `/storage/liberec3-tul`, `/storage/pruhonice1-ibot`, respectively | Liberec and Průhonice |
| `elmo.metacentrum.cz`, `metafzu.metacentrum.cz` | `/storage/praha5-elixir`, `/storage/praha1`, respectively | Dedicated ELIXIR and FZU access |

Each frontend maps `$HOME` to its native volume. For example, Skirit starts in `/storage/brno2/home/META_USERNAME`, while Tarkil starts on Praha1. To reach the same Brno2 files from Tarkil, use `cd "/storage/brno2/home/$(id -un)"`. Use the absolute storage path in scripts whose data must stay on the same volume across frontends and jobs. Check the current tables for aliases, restricted frontends, and decommissioned servers. For example, `/storage/praha1` remains a mounted path even though the old `storage-praha1.metacentrum.cz` endpoint was retired. [Frontend/storage relationship](https://docs.metacentrum.cz/en/docs/computing/infrastructure/frontend-storage), [Storages](https://docs.metacentrum.cz/en/docs/computing/infrastructure/storages), [Decommissioned storages](https://docs.metacentrum.cz/en/docs/computing/infrastructure/decommissioned-storages).

**Authentication.** Use the MetaCentrum password or a configured Kerberos SSH session on standard Grid frontends. The login guide documents a 10-hour ticket after normal frontend login. `klist` shows the actual expiry. Refresh with `kinit` before storage operations or submission if the ticket expired. `kdestroy` removes tickets from the selected cache, which can affect other work using it. MetaCentrum's training material advises against relying on SSH user keys for frontend authentication. [Log in](https://docs.metacentrum.cz/en/docs/access/log-in#kerberos), [MetaCentrum training material](https://docs.metacentrum.cz/img/meta/tutorials/2025_Vorel_Meta-for-EOSC.pdf#page=22).

To obtain a ticket on an already configured workstation, use the `META` realm. For first-time setup, use the provider's Kerberos guide for platform-specific packages and config. Keep GSSAPI credential delegation scoped to verified MetaCentrum hosts where downstream access needs it. The advanced guide's ticket example uses a different lifetime from normal frontend login, so check the expiry on the machine that runs the command. [Kerberos setup](https://docs.metacentrum.cz/en/docs/access/security/kerberos).

```bash
# Configured workstation. Type the password only at the Kerberos prompt.
kinit "${META_USER}@META"
klist

# Request a renewable ticket when the task needs one.
kinit -r 7d "${META_USER}@META"
klist
```

For browser access, select the identity provider specified by the service. Open OnDemand supports institutional login and the **e-INFRA CZ password** option. Its Files view browses mounted homes and project volumes, transfers files, and opens a terminal in the selected directory. Its **Home Directory** shortcut starts on Brno2. Check the actual path before editing or transferring. [OnDemand](https://docs.metacentrum.cz/en/docs/graphical/ondemand#files).

If login fails, distinguish SSH host verification, expired credentials, account state, and an unavailable frontend. Check the published fingerprint and outages, inspect tickets with `klist`, and use Perun or the profile for account or password issues. For a healthy alternative frontend, use the same explicit `/storage/<volume>/home/<login>` path. When escalating, record the frontend, local timestamp, and exact error with credentials removed. [Log in](https://docs.metacentrum.cz/en/docs/access/log-in), [MetaCentrum support](https://docs.metacentrum.cz/en/docs/support).

## Pick a data location

| Need | Use |
| --- | --- |
| Code, input, and results between Grid jobs | A home on an appropriate `/storage/<volume>/home/<login>` volume. Choose a nearby volume where feasible and check its quota and backup class. |
| Temporary files and computation | PBS scratch. Copy inputs in, write temporary output there, and copy results back before job exit. |
| Large shared working data | A group project directory authorized for the project, currently provisioned on `/storage/projects-du-praha` for new requests per the sharing guide. |
| Large object datasets, backup copies, or job staging | CESNET Data Storage Department S3 with the correct endpoint, group access, and retention. |
| Long-term research deposit or publication | A suitable National Repository Platform repository. |
| Medical, sensitive, or NDA-covered data | Follow the owner-approved environment. MetaCentrum directs this class of work to SensitiveCloud. |

[Types of data storage](https://docs.metacentrum.cz/en/docs/data/types-of-storage), [Data sharing](https://docs.metacentrum.cz/en/docs/data/data-sharing), [CESNET S3 service](https://docs.du.cesnet.cz/en/docs/object-storage-s3/s3-service).

## Transfer files

Use a frontend for moderate transfers, defined in the data guide as **up to 500 files and up to 50 GB**. If either threshold is exceeded, use the direct NFS storage endpoint. A full storage path is useful when going through a frontend. On a direct endpoint, an unqualified remote path is relative to that endpoint's home. Verify the destination path and available space before uploading. [Data handling](https://docs.metacentrum.cz/en/docs/data/large-data), [Storage endpoints](https://docs.metacentrum.cz/en/docs/computing/infrastructure/storages).

```bash
# Workstation. Moderate file through the frontend.
scp ./input.dat "$META_USER@skirit.metacentrum.cz:/storage/brno2/home/$META_USER/input.dat"
scp "$META_USER@skirit.metacentrum.cz:/storage/brno2/home/$META_USER/result.dat" ./result.dat

# Larger file directly to the intended volume.
scp ./dataset.tar "$META_USER@storage-brno2.metacentrum.cz:dataset.tar"

# Preview a directory upload, then repeat without -n after checking the listing.
rsync -avhPn --itemize-changes ./dataset/ "$META_USER@storage-brno2.metacentrum.cz:dataset/"
rsync -avhP --itemize-changes ./dataset/ "$META_USER@storage-brno2.metacentrum.cz:dataset/"

# Download a file via interactive SFTP.
sftp "$META_USER@storage-brno2.metacentrum.cz"
```

Inside SFTP, use `pwd`, `ls`, `get result.dat`, `put input.dat`, and `bye`. Use `get -r` or `put -r` for a directory. On Windows, use an SFTP client such as WinSCP with the same direct endpoint. For `rsync`, a trailing slash on the source copies its contents. `-P` shows progress and keeps partial files for retry, and `-a` preserves archive metadata. Leave `--delete` out of a simple copy. A dry run lets you inspect collisions and any explicitly intended deletions. Compare file counts or a checksum at both ends before removing the source. [Transfer commands](https://docs.metacentrum.cz/en/docs/data/large-data#useful-commands).

A direct storage endpoint generally accepts a restricted set of remote commands instead of an interactive shell. The published list includes `ls`, `du`, `ncdu2`, `scp`, `rsync`, `tar`, `getfacl`, and `setfacl`. CERIT endpoints differ. Local Linux or macOS NFSv4 mounting is an advanced administrator setup using Kerberos and a local keytab. Follow the platform instructions and preserve any existing keytab when configuring it. [Direct storage access](https://docs.metacentrum.cz/en/docs/data/direct-access-storages), [Mount storages locally](https://docs.metacentrum.cz/en/docs/computing/infrastructure/mount-storages).

```bash
# Workstation. Inspect the direct endpoint home.
ssh "$META_USER@storage-brno2.metacentrum.cz" ls -la

# Frontend with a valid ticket. Inspect, then initiate a storage-to-storage copy.
ssh storage-plzen1.metacentrum.cz 'ls -ld ~/dataset'
ssh storage-brno2.metacentrum.cz 'mkdir -p ~/from-plzen'
ssh storage-plzen1.metacentrum.cz 'rsync -avhPn ~/dataset/ storage-brno2.metacentrum.cz:~/from-plzen/dataset/'
ssh storage-plzen1.metacentrum.cz 'rsync -avhP ~/dataset/ storage-brno2.metacentrum.cz:~/from-plzen/dataset/'

# For a CERIT source, initiate the pull from the target storage.
ssh storage-plzen1.metacentrum.cz 'scp storage-brno12-cerit.metacentrum.cz:~/result.dat ~/cerit-result.dat'
```

Put long storage-to-storage copies in a small-resource PBS batch script with sufficient walltime, so the transfer can run independently of the frontend session. Place the verified copy command after directives such as `#PBS -l select=1:ncpus=1:mem=1gb:scratch_local=1gb` and `#PBS -l walltime=04:00:00`, then submit with `qsub copy_files.sh`. `wget -O ./input.dat 'https://example.org/input.dat'` pulls a web-accessible file into the current working space. Schedule a job for large or long downloads. Pack many small files into archives when they can be handled together. Use `tar -cf dataset.tar dataset/` to pack and `tar -tf dataset.tar` to verify the listing, preferably on compute for big jobs. Keep room for both versions while creating the archive. [Data handling](https://docs.metacentrum.cz/en/docs/data/large-data).

## Scratch and staging in jobs

Request a scratch resource and size explicitly. A job without a scratch request can receive a plain directory on the node's system disk at `/var/tmp/pbs.<jobid>`. Set `TMPDIR` to the allocated scratch for applications that honor it. Use `SCRATCHDIR`, `SCRATCH_TYPE`, and `SCRATCH_VOLUME` to inspect the job's assignment. [Scratch storages](https://docs.metacentrum.cz/en/docs/computing/infrastructure/scratch-storages).

| PBS selection | Example and use |
| --- | --- |
| `scratch_local` | `select=1:ncpus=1:mem=4gb:scratch_local=20gb` for routine one-node jobs |
| `scratch_ssd` | `select=1:ncpus=1:mem=4gb:scratch_ssd=20gb` for I/O-heavy workloads. Check node support. |
| `scratch_shm` | `select=1:ncpus=1:mem=20gb:scratch_shm=true` for RAM scratch. Reserve memory for files and the application together. Contents vanish when the job ends. |
| `scratch_shared` | Add `scratch_shared=20gb` to the supported job selection where multiple nodes need a common workspace. |
| `multijob=brno` or `multijob=plzen` | Fast regional BeeGFS scratch under `/scratch/multijob-brno/<login>/` or `/scratch/multijob-plzen/<login>/`. The user creates and reuses the project path. Check supported submission frontends and nodes. |
| `multijob=global` | Slower CephFS at `/scratch/multijob-global/<login>/` for independent jobs reusing a user-managed project path. |

The scratch guide describes the Bee-specific `scratch_shared` plus `cl_bee=True` form as discontinued in September 2026. Treat multijob storage as working space and keep the only copy of each dataset elsewhere. Ordinary disk scratch can disappear at job end or be cleaned up earlier than the 14-day upper bound. [Scratch types and cleanup](https://docs.metacentrum.cz/en/docs/computing/infrastructure/scratch-storages).

```bash
#!/bin/bash
#PBS -N stage_example
#PBS -l select=1:ncpus=1:mem=4gb:scratch_local=20gb
#PBS -l walltime=01:00:00

set -euo pipefail
project="/storage/brno2/home/$(id -un)/my-project"
: "${SCRATCHDIR:?PBS scratch is required}"
: "${PBS_JOBID:?run under PBS}"
cd -- "$SCRATCHDIR"
export TMPDIR="$SCRATCHDIR"

cp -- "$project/input.dat" ./input.dat
# Replace this example operation with the application's actual command.
wc -l < ./input.dat > ./result.txt

destination="$project/results/$PBS_JOBID"
mkdir -p -- "$destination"
cp -- ./result.txt "$destination/result.txt"
cmp -- ./result.txt "$destination/result.txt"
clean_scratch
```

This example checks the copied output before cleanup and assigns a new results directory per job ID. Leave time and quota for stage-out, and keep the absolute output path visible in the job or submission record. On failure, copy any recoverable data as soon as possible. Shared and multijob scratch require coordination with other jobs before cleanup. [Getting started with HPC](https://docs.metacentrum.cz/en/docs/computing/run-basic-job), [Scratch storages](https://docs.metacentrum.cz/en/docs/computing/infrastructure/scratch-storages).

## Quotas

Check the quota overview at frontend login or in PBSmon before copying a large dataset. Most home volumes limit both bytes and files, and each volume has its own limits. If the file limit is the issue, consider archiving small files and freeing originals only after verification. A large tree walk is better run on the direct endpoint, and a long scan belongs in a scheduled job. [Quotas](https://docs.metacentrum.cz/en/docs/data/quotas), [PBSmon storage overview](https://my.metacentrum.cz/storage-spaces).

```bash
# From a frontend. Write the report to an existing location with space.
ssh storage-brno2.metacentrum.cz 'ncdu2 -x -o - .' > "$HOME/brno2-usage.json"
ncdu2 -f "$HOME/brno2-usage.json"
```

In the viewer, `s` sorts by size and `c` followed by `C` finds directories with many files. If the report would be large, compress the stream, and place it on a volume with quota or in job scratch. Before deleting, verify the path, ownership, and an independent copy of valuable data. [Quota inspection](https://docs.metacentrum.cz/en/docs/data/quotas#find-your-large-data).

The node's root filesystem has a separate **1 GB** quota. Common causes are temporary files in `/tmp` and large PBS stdout/stderr spool files under `/var/spool`. On the node named in the notification, run `check-local-quota`, preserve valuable files, clear the identified files, and check again. For future jobs, set `TMPDIR="$SCRATCHDIR"` and direct large application logs into scratch. Copy the logs you need to results before cleanup. [Root filesystem quota](https://docs.metacentrum.cz/en/docs/data/quotas#root-filesystem-quota).

## Share working data

- **Team-sized data that fits personal quota.** Ask MetaCentrum support to create a Unix group and provide member logins and at least one group manager. Establish a dedicated shared subdirectory. File ownership determines whose quota is charged. The manager uses Perun for membership. The guide documents `chgrp PROJECT_GROUP <shared-directory>` and `chmod g+s <shared-directory>` for group inheritance, `newgrp PROJECT_GROUP` for a frontend shell, and `#PBS -W group_list=PROJECT_GROUP` with `#PBS -W umask=002` for jobs. Check the caller's effective group and the resulting permissions. The NFS guide describes cases that need explicit group correction after a job. Avoid granting access to the whole home. [Group sharing](https://docs.metacentrum.cz/en/docs/data/data-sharing#group).
- **Large or long-lived collaboration.** Ask support for a project directory and its exact path. New directories generally use CephFS under `/storage/projects-du-praha`, while some older groups use `/storage/projects` or `/storage/projects2`. Project data are charged to the project rather than personal quotas. Prefer the documented `sync_with_group PROJECT_GROUP ./results/ /storage/projects-du-praha/PROJECT_GROUP/` workflow for new data destined for CephFS project space. Check the target against the assignment. [Project directories](https://docs.metacentrum.cz/en/docs/data/data-sharing#project-directory).
- **Fine-grained NFS access.** Inspect the ACL using the MetaCentrum wrapper, then preview and apply the minimum grant. The helper also supports `readwrite`, `undo`, `list`, and `show --raw`. Recursive changes can hit files owned by collaborators. Parent ACL removal can break sharing elsewhere. [ACL sharing](https://docs.metacentrum.cz/en/docs/data/data-sharing#sharing-with-acl-usage).

```bash
share_dir="/storage/brno2/home/$(id -un)/share"
share-dir-nfsfacl show "$share_dir"
share-dir-nfsfacl -n read "$share_dir" @PROJECT_GROUP
share-dir-nfsfacl read "$share_dir" @PROJECT_GROUP
share-dir-nfsfacl show --raw "$share_dir"
```

## Backups and recovery

Check the column **Backup Class** for the exact volume. The general backup page describes daily snapshots, but the per-volume table explicitly lists exceptions. Class 0 has no backup. Class 2 has daily same-hardware snapshots that can help after accidental deletion. Class 3 adds an off-hardware copy. The docs describe roughly two weeks of daily snapshot retention. Keep an independent copy for valuable data. Scratch provides no recovery guarantee. [Storage backup classes](https://docs.metacentrum.cz/en/docs/computing/infrastructure/storages#backup-class-description), [Backup policy](https://docs.metacentrum.cz/en/docs/data/metacentrum-backup).

For an accidental deletion on a covered volume, contact `meta@cesnet.cz` promptly. Include your login, exact absolute path and volume, approximate deletion time and time zone, last known version, and any relevant job ID. The recovery FAQ describes morning snapshots around 06:00–07:00 local time. Changes made after the last snapshot may be missing. Ask for the recovered version to land in a fresh path if current files also need to be retained. [Deleted-file recovery](https://docs.metacentrum.cz/en/docs/support/faqs-content/accident-deleted-file), [MetaCentrum support](https://docs.metacentrum.cz/en/docs/support).

## CESNET services and external sharing

**CESNET S3.** Use Gatekeeper to obtain credentials and select an authorized endpoint. Set up a private credentials file outside the repository with mode `600`. The MetaCentrum guide supports `s5cmd` for large datasets and also lists `rclone` and `s3cmd`. Create the intended stage-out bucket in advance and confirm the exact bucket and prefix before a job writes to it. `https://s3.cl4.du.cesnet.cz` is the documentation example. Use the endpoint assigned to the account or project. The old HSM path `/storage/du-cesnet` was retired in May 2024. [Storage Department services](https://docs.metacentrum.cz/en/docs/data/storage-department), [Gatekeeper](https://gatekeeper.du.cesnet.cz/), [CESNET S3 clients](https://docs.du.cesnet.cz/en/docs/object-storage-s3/s3-clients).

```bash
# Inside an authorized PBS job with a private named profile already configured.
S3_CREDENTIALS="/storage/brno2/home/$(id -un)/.aws/credentials"
S3_ENDPOINT='https://s3.cl4.du.cesnet.cz'
S3_BUCKET='PROJECT_BUCKET'
S3_PROFILE='project-profile'
s5cmd --credentials-file "$S3_CREDENTIALS" --profile "$S3_PROFILE" \
  --endpoint-url "$S3_ENDPOINT" cp "s3://$S3_BUCKET/inputs/input.dat" "$SCRATCHDIR/"
s5cmd --credentials-file "$S3_CREDENTIALS" --profile "$S3_PROFILE" \
  --endpoint-url "$S3_ENDPOINT" cp "$SCRATCHDIR/result.dat" "s3://$S3_BUCKET/results/$PBS_JOBID/"
```

Use an object copy for targeted staging. Directory synchronization can remove destination objects, so scope the prefix and preview any intended mirror operation. CESNET's S3 service guide directs long-term preservation and public research deposit to the National Repository Platform. [S3 service overview](https://docs.du.cesnet.cz/en/docs/object-storage-s3/s3-service), [National Repository Platform](https://docs.nrp.eosc.cz).

**FileSender.** Use this service for time-limited transfers to a recipient. The MetaCentrum guide lists files up to 1.9 TB and retention up to 30 days. The account holder can use the web UI or download the Python CLI configuration from **My Profile** after creating an API secret. Protect the config and download URLs as credentials. The example sends an email when executed. Use it with an authorized recipient and schedule heavy transfers in line with Grid frontend limits. [FileSender procedure](https://docs.metacentrum.cz/en/docs/data/filesender), [CESNET FileSender](https://filesender.cesnet.cz).

```bash
module add filesender/0-cli
export FILESENDER_CONFIG="$HOME/.filesender/filesender.py.ini"
filesender.py -s 'Project results' -r recipient@example.org result.tar.gz
```

Let the downloaded configuration supply the CLI identity and omit `-u`. If **My Profile** does not show the CLI options for a new account, the guide suggests sending a dummy file to yourself to initialize upload history. For receiving, use the download link from the notification, for example `wget -O ./result.tar.gz "$FILESENDER_DOWNLOAD_URL"`. Keep a durable copy wherever the project retains its records. [FileSender CLI](https://docs.metacentrum.cz/en/docs/data/filesender).
