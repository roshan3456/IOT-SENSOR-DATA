# System architecture and validation evidence

```mermaid
flowchart TD
   A[AI4I benchmark CSV or generated demonstration CSV] --> B[Schema and data validation]
   B --> C[Stratified training/test split]
   C --> D[Three-fold model comparison]
   D --> E[Threshold selection from training folds]
   E --> F[Saved scikit-learn pipeline]
   C --> G[Held-out evaluation]
   F --> G
   F --> H[FastAPI inference service]
   H --> I[Responsive AEGIS web dashboard]
   H --> J[Local SQLite alert history]
   B --> K[Read-only sensor record replay]
   K --> I
   G --> L[Metrics and predictions exports]
   L --> I
```

## What is and isn't demonstrated

The deliverable consists of a working **local software prototype**. The features and endpoints are testable locally. The included dataset is generated solely to permit offline execution. Earlier third-party execution evidence is preserved in `evidence/` and is not asserted to validate this rebuilt application. Production claims are excluded. Industrial PLC/MQTT communication, time-to-failure prediction, hardware deployment and real-world performance remain outside the implementation scope.

## Validation baseline

- Automated tests: 14 passed.
- New demonstration dataset: 3,500 rows (fixed seed 42).
- Model: selected by training-only cross-validation. See `artifacts/metadata.json` for exact result.
- Metrics must never be quoted without explicitly stating `SYNTHETIC_DEMO_NOT_UCI`.
- No guarantee is offered about accuracy on operational equipment.

## Future research pathways

1. Obtain UCI AI4I CSV directly from UCI, rerun training, compare with this demo only as separate experimental conditions.
2. Add chronological testing on genuinely timestamped equipment streams.
3. Evaluate site-specific alert burden, calibration and decision costs with maintenance personnel subject to ethics approval if human research is included.
4. Add authenticated access and monitored MQTT adapter in a separate, safety-reviewed environment.
