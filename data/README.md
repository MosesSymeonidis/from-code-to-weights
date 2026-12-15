# Copied input data

| Input | Workspace source | Use |
| --- | --- | --- |
| [AzurePackingTraceV1.sqlite.gz](azure/AzurePackingTraceV1.sqlite.gz) | `nc16-experiments/benchpilot-trace-t4/inputs/AzurePackingTraceV1.sqlite` | Raw Azure Trace for Packing 2020 snapshot for the trace-driven harness. |
| [Open dataset](benchpilot/open-dataset/) and [second dataset](benchpilot/second%20dataset/) | `datasets/` | Local BenchPilot source datasets preserved with their original file layouts. |
| [Frozen study scenarios and traces](../results/outputs/correctness_evaluation/) | Screened research-data companion | Evaluated balanced and rectangular scenario panels and archived backend traces. Additional synthetic performance panels and Azure-derived evidence are indexed in the manuscript map. |

To prepare the raw Azure database after cloning, run from the repository root:

```sh
gzip -dk data/azure/AzurePackingTraceV1.sqlite.gz
sha256sum data/azure/AzurePackingTraceV1.sqlite
```

The expected SHA-256 is `bb7e935b0bea31389b99060035f50371e384bb192baf8ed5e75b863f00b8159e`, as recorded in the [trace experiment manifest](../results/trace_driven_scalability/EXPERIMENT_MANIFEST.json).

The Azure loader in the [trace experiment](../artifact/EXPERIMENTS.md) accepts `--sqlite "$PWD/data/azure/AzurePackingTraceV1.sqlite"` when preparing its cache in an assembled experiment tree. Use an absolute path to the copied database if running from another directory.

Microsoft Azure Trace for Packing 2020 is attributed to Microsoft under CC BY 4.0. See the [dataset and transformation notes](../artifact/THIRD_PARTY.md).
