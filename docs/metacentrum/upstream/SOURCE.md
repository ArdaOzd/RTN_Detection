# MetaCentrum documentation snapshot

This snapshot credits CESNET and the contributors to the MetaCentrum User Documentation. The upstream repository licenses its documentation under Creative Commons Attribution 4.0 International. The source and official text exports are copied without edits. The manifests and this note were added for RTN. [Upstream source and contributor history](https://github.com/CESNET/metacentrum-user-docs/commits/main/) · [Copied license](LICENSE) · [Creative Commons license](https://creativecommons.org/licenses/by/4.0/)

## Read offline

- [Official English Markdown export](rendered/llms-full.txt) combines all 260 published pages in one file. Search for `(/en/docs/computing/run-basic-job)` in the export to jump to the beginning of that page. Some Fumadocs component markup is present in the official export. [Live export](https://docs.metacentrum.cz/en/llms-full.txt)
- [Official per-page URL list](rendered/llms.txt) indexes the same 260 routes. The URLs point to the official per-page Markdown exports. [Live list](https://docs.metacentrum.cz/en/llms.txt)
- [Welcome source](content/docs/welcome.mdx) is the corresponding local MDX entry. To locate images and downloads mentioned in the source or export, map `/img/…` to `public/img/…` under this directory. [Official welcome page](https://docs.metacentrum.cz/en/docs/welcome)

## Source and coverage

The source is pinned to commit `c8c336af73091d638bd5b19a6463a03adb4b1537` from 2026-12-01 at 07:07:17 UTC. The Git tree is `b793a9d15aa07bf1480823f5db7398329dde1805`. The official GitHub source archive retrieved for the mirror had SHA-256 `eeb740f339a560fdcd197a49d60b325192b9762ebea22ada97c0327eb1f520c2`. [Pinned source and commit](https://github.com/CESNET/metacentrum-user-docs/commit/c8c336af73091d638bd5b19a6463a03adb4b1537) · [Archive](https://codeload.github.com/CESNET/metacentrum-user-docs/tar.gz/c8c336af73091d638bd5b19a6463a03adb4b1537)

[Git blob manifest](git-blobs.tsv) records the mode, hash and path for each of the 538 copied source entries. This includes all 293 entries in `content/docs`, including 262 MDX entries, 26 navigation files and five Markdown includes. It also includes the local table and footer components, the original README and license, and 237 static assets under `public/img`. Git symlinks are preserved. Forty-one resolve within the snapshot and seven point to files absent upstream. The seven absent aliases are `allinea-ddt`, `intel`, `pgi-cdk`, `total-view`, `clcbio-genomics-wb`, `java`, and `wolfram-math`, all under `content/docs/software/fields`.

The live English exports were captured independently on 2026-12-03 at 16:25:31 UTC. The export headings match the per-page list, including `sandbox/welcome`. The snapshot has no confirmed deployment commit for those live responses. [Export checksums](rendered/SHA256SUMS)

The repository's application code, fonts, prompt template, login message and old Wiki redirect table are outside the source snapshot. The site links out to separate services, including Cloud, Kubernetes, AI as a Service, external videos, community tutorials and live resource status. The Turbomole vendor license PDF remains online because its redistribution rights are unconfirmed. The primary source retains all its links. [Turbomole license PDF on MetaCentrum](https://docs.metacentrum.cz/img/meta/software/sw-list/turbomole-enduser-license.pdf)

## Verify or refresh

Use Python 3.9 or later. This check compares local bytes and symlink modes with the pinned Git blob manifest, verifies both export checksums, and compares the exported document headings with the official page list.

```sh
python3 docs/metacentrum/verify-upstream.py
```

To prepare a refresh, run the following from the RTN root. It stores a new candidate in a temporary directory for review.

```sh
refresh_dir=$(mktemp -d)
git clone --filter=blob:none --single-branch \
  https://github.com/CESNET/metacentrum-user-docs.git "$refresh_dir/official"
revision=$(git -C "$refresh_dir/official" rev-parse HEAD)
candidate="$refresh_dir/upstream"
excluded=public/img/meta/software/sw-list/turbomole-enduser-license.pdf
mkdir -p "$candidate/rendered"
git -C "$refresh_dir/official" archive --output="$refresh_dir/source.tar" "$revision" \
  LICENSE README.md content/docs components public/img
tar -xf "$refresh_dir/source.tar" -C "$candidate" --exclude="$excluded"
git -C "$refresh_dir/official" ls-tree -r --full-tree "$revision" -- \
  LICENSE README.md content/docs components public/img |
  awk -F '\t' -v excluded="$excluded" '$2 != excluded {split($1,v," "); print v[1] "\t" v[3] "\t" $2}' \
  > "$candidate/git-blobs.tsv"
curl -fsSLo "$candidate/rendered/llms-full.txt" https://docs.metacentrum.cz/en/llms-full.txt
curl -fsSLo "$candidate/rendered/llms.txt" https://docs.metacentrum.cz/en/llms.txt
(cd "$candidate/rendered" && shasum -a 256 llms-full.txt llms.txt > SHA256SUMS)
python3 docs/metacentrum/verify-upstream.py "$candidate"
git -C "$refresh_dir/official" show -s --format='%H %T %cI' "$revision"
date -u '+%Y-%m-%dT%H:%M:%SZ'
```

Review the changed routes and license, then update this provenance note and the RTN catalog alongside the refreshed files. Keep the Git revision and the export capture time distinct.
