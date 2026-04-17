# Architecture Notes

The benchmark harness is organized around a few stable concepts:

- Sweep configuration: defines the experimental matrix.
- Workload generation: produces requests with target batch, length, and concurrency patterns.
- Backend/runtime profile: models or executes the inference path.
- Result aggregation: computes latency, throughput, and memory summaries.
- Reporting: renders comparisons that are useful for runtime characterization.

The initial implementation uses deterministic backend profiles so the repository can be run and tested anywhere. The interfaces are intentionally shaped so real backends can later be plugged in with minimal churn.
