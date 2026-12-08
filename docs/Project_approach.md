# Industrial AI Intelligence System

## Current Project Approach and MVP Plan

**Document purpose:** This document defines the project's agreed current
direction, initial implementation scope, architecture, development
sequence, and evaluation principles.

**Status:** Proposed approach --- implementation and experimental
results are not yet established.

------------------------------------------------------------------------

## 1. Project Vision

The long-term vision is an **intelligent multi-agent system for
industrial predictive maintenance and fault investigation**. The system
is intended to support condition monitoring, anomaly detection, fault
investigation, technical evidence retrieval, maintenance prioritization,
and traceable reporting across different types of industrial machinery.

The initial implementation will be deliberately narrower:

> **Build a bearing-focused predictive maintenance and fault
> investigation MVP using the Paderborn University Bearing Dataset,
> while designing the software architecture so it can later expand to
> other rotating machinery.**

This distinction is important. The long-term vision remains
multi-machine, but the first validated use case is bearing condition
monitoring.

## 2. Initial Scope

### Included in the MVP

-   One target component class: rolling-element bearings used in
    rotating machinery.
-   Paderborn University Bearing Dataset as the primary dataset.
-   Vibration and motor-current signal analysis where the relevant
    recordings provide those channels.
-   Window-based signal processing and feature extraction.
-   Data-quality validation before model inference.
-   Unsupervised anomaly detection.
-   Supervised classification of known bearing conditions.
-   A deep-learning approach for comparison with feature-based methods.
-   A thin LangGraph workflow from the beginning.
-   Focused retrieval-augmented generation (RAG) over a small collection
    of relevant bearing documents.
-   Investigation reports that distinguish observations, predictions,
    and hypotheses.
-   Simulated streaming/replay for demonstration, clearly labelled as
    replay rather than a live plant feed.

### Not included as validated capabilities

-   General-purpose monitoring of multiple machine types.
-   Pressure, temperature, or other sensor fields unless a selected
    dataset or future integration actually provides them.
-   Real plant integration or a production live data stream.
-   Autonomous machine control or safety-critical decisions.
-   Validated remaining useful life (RUL) estimation from the initial
    Paderborn dataset.
-   Genuine engineer-confirmed maintenance outcomes from public data.

These may be future extensions, but must not be represented as completed
capabilities.

## 3. Dataset Strategy

### Primary dataset: Paderborn University Bearing Dataset

Official source:
https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter/data-sets-and-download

The dataset is the initial focus because it includes vibration and
motor-current measurements and contains healthy, artificially damaged,
and real-damage bearing states. It also includes different operating
conditions and supporting information about damage and measurements.

The first task is a **dataset audit**, not immediate model training. The
audit should establish:

-   Available files and their formats.
-   Signal channels and sampling rates for each recording.
-   Label definitions and mapping.
-   Bearing identities and damage categories.
-   Operating-condition metadata.
-   Missing, inconsistent, or unusable records.
-   Which recordings can be used for each experiment.
-   Dataset terms and attribution requirements.

The dataset is high-frequency waveform data. Monitoring will therefore
be implemented as window-based signal processing and inference, not as
direct use of generic low-frequency telemetry fields.

### Dataset limitations to test and report

-   Generalization from artificially damaged bearings to real-damage
    bearings must be evaluated explicitly.
-   Performance across operating conditions must be assessed rather than
    assuming one condition represents all conditions.
-   Results should be reported by damage category and split, not only as
    one aggregate score.
-   A benchmark result does not establish performance in a real
    industrial plant.

### Supporting datasets --- deferred

-   **CWRU Bearing Dataset:** optional secondary sanity-check benchmark.
    It is widely used and may be close to saturated for common
    classification tasks; high accuracy alone is not a meaningful
    headline result.
    -   https://engineering.case.edu/bearingdatacenter/welcome
-   **NASA IMS Bearing Dataset:** possible later extension for
    degradation/prognostics and RUL research.
    -   https://data.nasa.gov/dataset/ims-bearings
-   **Paderborn run-to-failure data:** defer until the core MVP is
    working and the official source, access conditions, and download
    size have been independently verified.
    -   https://zenodo.org/records/10868257
-   **MIMII:** possible future acoustic anomaly-detection extension, not
    part of the initial bearing MVP.
    -   https://zenodo.org/records/3384388

Do not download large optional datasets during the initial
implementation.

## 4. Data Pipeline

Proposed initial pipeline:

1.  **Ingestion:** load the selected Paderborn recordings and associated
    metadata.
2.  **Data audit:** inspect formats, channels, sampling rates, labels,
    identities, and operating conditions.
3.  **Data-quality checks:** detect missing or corrupt samples, invalid
    values, duplicate records, timestamp/metadata inconsistencies, and
    channel issues where applicable.
4.  **Segmentation:** divide waveforms into documented windows using a
    consistent segmentation policy.
5.  **Feature extraction:** calculate appropriate time-domain and
    frequency-domain features for the classical ML baseline.
6.  **Label preparation:** map the source labels to a documented
    task-specific label scheme.
7.  **Split construction:** split at bearing identity level, not
    randomly at window level.
8.  **Training and evaluation:** train models only on the training
    partition and evaluate on held-out bearing identities.

Overlapping windows from the same bearing must not be allowed to leak
across training, validation, and test partitions. Where feasible,
operating-condition generalization should also be evaluated with a
deliberately held-out condition or a separate experiment.

## 5. Model Development and Evaluation

The project will use distinct experiments for distinct tasks. Anomaly
detection and supervised fault classification are not interchangeable
tasks and should not be compared using a single metric.

### Stage A --- Feature-based baseline

-   Extract documented statistical and signal-processing features from
    waveform windows.
-   Use **Isolation Forest** for unsupervised anomaly detection.
-   Use **XGBoost** for supervised classification when reliable labels
    are available.
-   Establish reproducible preprocessing, split definitions, and
    baseline metrics.

### Stage B --- Deep-learning comparison

Select one initial approach based on the dataset audit and available
compute:

-   **1D CNN:** supervised waveform-based classification; or
-   **Autoencoder:** learn normal signal patterns and use reconstruction
    behaviour for anomaly detection.

The deep-learning approach must be compared with the appropriate
classical baseline on the same task and leakage-resistant split. Do not
select a model solely because it is more complex.

### Evaluation principles

-   Split by bearing identity, never by randomly distributing
    overlapping windows.
-   Keep preprocessing and feature selection fitted only on training
    data.
-   Report the exact split strategy and class distribution.
-   Use task-appropriate metrics:
    -   Classification: precision, recall, F1-score, confusion matrix,
        and per-class results.
    -   Anomaly detection: precision/recall or F1 where labels support
        them, plus ranking/threshold analysis and false-alarm behaviour.
-   Report performance by damage type and operating condition where
    possible.
-   Examine false positives, false negatives, and uncertainty.
-   Investigate the artificial-damage versus real-damage performance
    gap.
-   Treat CWRU, if used later, as a sanity check rather than proof of
    industrial generalization.
-   Do not make RUL claims unless a suitable run-to-failure dataset and
    evaluation protocol are introduced.

## 6. Multi-Agent Architecture

A thin **LangGraph skeleton should be introduced early**, rather than
postponed until the end. It will initially contain simple or stub
implementations and gain real capabilities incrementally.

Proposed workflow:

``` text
Dataset / Simulated Signal Replay
              |
              v
      Data Validation Node
              |
              v
     Signal Processing Node
              |
              v
    Anomaly Detection Node
              |
              v
       Diagnosis Node
              |
              v
    RAG Evidence Retrieval Node
              |
              v
    Investigation / Report Node
              |
              v
       Human Review
```

The exact graph may branch or loop as the implementation matures. For
example, a diagnosis node may request additional evidence or compare
outputs from independent monitoring methods.

### Initial logical responsibilities

-   **Data-quality and signal-processing component:** validates inputs,
    segments signals, and prepares features or waveforms.
-   **Anomaly-monitoring component:** detects deviations from learned or
    defined normal behaviour.
-   **Fault-classification/diagnosis component:** estimates likely known
    fault categories when supported by the model and labels.
-   **Evidence-retrieval component:** retrieves relevant passages from
    the selected bearing documents.
-   **Investigation/reporting component:** assembles evidence, model
    outputs, uncertainty, and limitations into a traceable report.
-   **Human reviewer:** evaluates consequential recommendations; the
    system does not autonomously control equipment.

The original broader design contains additional specialist
responsibilities such as risk estimation, degradation/RUL, maintenance
planning, and independent diagnosis. These should be introduced only
when the data and evaluation methods support them. Avoid creating nine
nominal agents before the underlying capabilities exist.

### Transparency of node status

Every node/output should make its status explicit, for example:

-   `simulated` --- placeholder or synthetic demonstration output.
-   `experimental` --- generated by a prototype that has not been
    adequately validated.
-   `validated_on_dataset` --- evaluated under the documented
    experimental protocol.
-   `unavailable` --- the required evidence or input is absent.

A stub must never be presented as a functioning intelligent agent.

## 7. RAG and Technical Evidence

Start with a small, focused corpus of relevant bearing documents, such
as:

-   Bearing manufacturer technical documentation.
-   Bearing fault and failure-mode references.
-   Maintenance and inspection guidance.
-   Relevant dataset documentation and label definitions.

The RAG component should retrieve supporting evidence for an
investigation. It must not invent a root cause or turn a model
prediction into a confirmed diagnosis.

Reports should distinguish:

1.  **Observations:** directly measured signal characteristics,
    data-quality findings, and retrieved source evidence.
2.  **Predictions:** model-generated anomaly scores or predicted fault
    categories.
3.  **Hypotheses:** possible explanations that require further
    inspection or confirmation.
4.  **Limitations:** missing data, uncertainty, unsupported fields, and
    known dataset constraints.

Citations or document references should be retained so that an engineer
can trace the evidence.

## 8. Maintenance Feedback and Synthetic Records

Public bearing datasets do not provide genuine engineer-confirmed
maintenance outcomes for this project. Therefore:

-   Any maintenance case history created for demonstration must be
    labelled **synthetic**.
-   Synthetic records must not be mixed with real observations or
    represented as field evidence.
-   The data model can demonstrate how an engineer would record an
    inspection, action, replaced component, and outcome.
-   A genuine feedback loop can be developed later when verified
    maintenance records become available.

## 9. Risk, Severity, and RUL

Keep these concepts separate:

-   **Anomaly score:** how unusual the observed signal or feature
    pattern is relative to the model's reference.
-   **Fault prediction:** the model's estimate of a known fault
    category.
-   **Failure probability/risk:** a probability estimate over a defined
    time horizon, requiring appropriate outcome data and calibration.
-   **Severity:** the consequence or seriousness of a condition,
    requiring a defined engineering rubric or supporting evidence.
-   **RUL:** estimated remaining useful life, requiring suitable
    degradation/run-to-failure data and a defensible target definition.

Do not derive a failure probability, severity score, or RUL merely by
relabelling an anomaly score.

## 10. Safety and Human Oversight

The MVP is a decision-support and investigation demonstration. It must
not directly control machinery, change operating setpoints, or execute
safety-critical actions.

Maintenance recommendations should be presented for qualified human
review. The system should expose evidence, confidence/uncertainty, and
limitations rather than presenting a generated answer as authoritative.

## 11. Revised Development Roadmap

1.  **Dataset audit:** inspect Paderborn files, channels, sampling
    rates, labels, bearing identities, and operating conditions.
2.  **Data-quality and preprocessing pipeline:** implement validation,
    segmentation, feature extraction, and documented label mapping.
3.  **Leakage-resistant evaluation setup:** construct bearing-level
    train/validation/test splits and define metrics.
4.  **Classical ML baseline:** implement Isolation Forest and XGBoost
    for their respective tasks.
5.  **Deep-learning experiment:** implement one 1D CNN or autoencoder
    and compare it fairly with the relevant baseline.
6.  **LangGraph skeleton:** establish the graph early with transparent
    stub nodes; progressively connect real components.
7.  **Focused RAG:** ingest a small bearing-document corpus and provide
    traceable evidence retrieval.
8.  **Investigation and reporting:** generate reports separating
    observations, predictions, hypotheses, and limitations.
9.  **Demonstration layer:** add simulated signal replay and a simple
    API/dashboard if useful to communicate the workflow.
10. **Future extensions:** consider CWRU sanity checks, NASA IMS-based
    RUL work, additional machine types, and real maintenance-history
    integration.

## 12. Definition of a Successful MVP

The MVP is successful when it can:

-   Load and audit the selected Paderborn data reproducibly.
-   Validate and prepare signals with documented preprocessing.
-   Detect anomalies and classify supported fault categories using
    clearly defined experiments.
-   Compare classical ML and one deep-learning approach without data
    leakage.
-   Show the LangGraph workflow and distinguish real prototype outputs
    from stubs.
-   Retrieve relevant bearing documentation and cite the evidence used.
-   Produce an investigation report that separates observations,
    predictions, hypotheses, and limitations.
-   Explain failure cases and generalization limits honestly.

A strong portfolio outcome is a reproducible, well-evaluated engineering
demonstration. It is not a claim of production or industry readiness.
