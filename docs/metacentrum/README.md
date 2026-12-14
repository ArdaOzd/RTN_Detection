# MetaCentrum reference for RTN

Use the guides for common MetaCentrum tasks and the local snapshot for the underlying documentation and command examples.

| Task | Start here |
| --- | --- |
| Submit, monitor, or troubleshoot OpenPBS jobs. Choose resources, queues, and scratch. | [PBS jobs](jobs.md) |
| Set up access, authenticate, transfer or share files, or check storage and quotas. | [Access and storage](access-and-storage.md) |
| Find software, load modules, run containers, or choose a graphical or hosted service. | [Software and services](software-and-services.md) |
| Find a source page or command example. | [Page and command catalog](catalog.md) |

## Find a command

Open the catalog for command names and their source pages. The [full rendered English manual](upstream/rendered/llms-full.txt) combines page text and examples captured from the live site in one offline file. The [rendered page list](upstream/rendered/llms.txt) gives the per-page Markdown URLs. From the repository root, search the pinned source or the rendered text for flags and complete examples. Replace `qstat` or `scratch_local` with the term you need.

```bash
rg -n '\bqstat\b' docs/metacentrum/catalog.md docs/metacentrum/upstream/content/docs
rg -n -F 'scratch_local' docs/metacentrum/upstream/content/docs
rg -n -F 'scratch_local' docs/metacentrum/upstream/rendered/llms-full.txt
```

## Before running RTN

The analysis entry points are [C4_RTN_analysis.ipynb](../../notebooks/C4_RTN_analysis.ipynb) and [C5_RTN_analysis.ipynb](../../notebooks/C5_RTN_analysis.ipynb). The notebooks include saved outputs. Supply the original FITS inputs separately. See the [RTN project README](../../README.md).

Set `base` to the intended acquisition directories or use an ordered manifest as described in the [CPU analysis guide](../rtn-cpu-analysis.md). The same guide covers the headless entry point, CPU budget, and scratch sizing. C5 reads image data from FITS extension 1. Run a small real-frame pilot before sizing a wider FEL job. For PBS jobs that use scratch, copy results to persistent storage before cleaning scratch.

## Snapshot and live references

The [local snapshot](upstream/) preserves the English MetaCentrum source files under [CC BY 4.0](upstream/LICENSE). Start with the [upstream welcome page](upstream/content/docs/welcome.mdx), or use the catalog to open a specific page. The [source and refresh notes](upstream/SOURCE.md) record the pinned revision, scope, and refresh procedure. For the live site, start with the [official MetaCentrum documentation](https://docs.metacentrum.cz/en/docs/welcome).

- Check current jobs, queue limits, machines, and storage quotas with [myMetaCentrum](https://my.metacentrum.cz/).
- Check current rules and account requirements in the [official terms and conditions](https://docs.metacentrum.cz/en/docs/access/terms).
- Check planned maintenance and incidents on the [MetaVO outages page](https://metavo.metacentrum.cz/en/news/outages.jsp). For help with an account, host, or job, see [MetaCentrum user support](https://docs.metacentrum.cz/en/docs/support).
- Follow external service manuals for current [OpenStack Cloud](https://docs.platforms.cloud.e-infra.cz/en/docs/overview), [CERIT-SC Kubernetes](https://docs.cerit.io/en/docs/platform/overview), and [AI as a Service](https://docs.cerit.io/en/docs/ai-as-a-service/introduction) instructions.
