# Industrial AI Intelligence System

## Project Discussion Record, Decisions, Rationale, and Open Questions

**Document purpose:** Consolidate the project vision, original design
discussions, dataset research, critical review, agreed corrections, and
current decisions discussed so far.

**Status:** Discussion record. It captures proposed decisions and
rationale; it does not imply that implementation or experiments have
been completed.

------------------------------------------------------------------------

## 1. Original Project Idea

The project began as an **Industrial AI Intelligence System --- an
intelligent multi-agent system for industrial predictive maintenance and
fault investigation**.

The intended system is more than an anomaly detector. Its broader
ambition is to:

-   Monitor industrial equipment condition.
-   Detect unusual behaviour in sensor data.
-   Investigate possible causes of abnormal behaviour.
-   Retrieve relevant technical manuals, maintenance guidance, and
    historical records.
-   Estimate failure risk and remaining useful life where the available
    data supports those estimates.
-   Prioritize maintenance actions.
-   Record investigation outcomes and learn from verified feedback.
-   Generate traceable reports for qualified human review.

The long-term concept is a multi-agent decision-support platform that
could eventually support multiple machine types. It must not
autonomously control safety-critical equipment.

## 2. Original Architecture Discussions

The original project documents described a larger specialist-agent
design, including responsibilities for:

1.  ML-based monitoring.
2.  Deep-learning-based monitoring.
3.  Data-driven diagnosis.
4.  Independent diagnosis.
5.  Research and RAG.
6.  Failure-risk estimation.
7.  Degradation and RUL estimation.
8.  Maintenance planning.
9.  Reporting.

The architecture discussions also covered:

-   LangGraph for orchestration.
-   Data storage and retrieval.
-   RAG over technical documents.
-   MCP and tool integration.
-   API and dashboard layers.
-   Deployment and observability.
-   Safety and human oversight.

### Key architectural principle

Do not build all nine specialist agents at the beginning. Start with a
small number of real, testable capabilities and expand the workflow
gradually. A large number of agent labels does not itself create a
capable system.

## 3. Initial Technical Design Principles

The discussions established the following separation of
responsibilities:

-   Numerical ML/DL models should process sensor signals and perform
    tasks such as anomaly detection or classification.
-   RAG should retrieve technical evidence from manuals, standards, and
    relevant documents.
-   An LLM should interpret and communicate grounded evidence, not
    invent sensor measurements or diagnoses.
-   LangGraph should orchestrate the workflow, route tasks, and manage
    state.
-   Human reviewers should remain responsible for consequential
    maintenance decisions.

A dedicated data-quality layer was identified as necessary. It should
help distinguish a machine abnormality from issues such as missing,
duplicated, corrupt, inconsistent, or otherwise unreliable sensor data.

The system should also maintain structured records of investigations and
outcomes where those records genuinely exist.

## 4. Initial Dataset Research

The project considered several public bearing and machine-condition
datasets. The key conclusion was that no single public dataset supports
every proposed project capability.

### 4.1 Paderborn University Bearing Dataset --- selected primary dataset

Official page:
https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter/data-sets-and-download

Reasons for selecting it:

-   It contains vibration and motor-current measurements.
-   It includes healthy bearings, artificially damaged bearings, and
    real-damage bearings from accelerated lifetime tests.
-   It includes multiple operating conditions and supporting
    measurement/damage information.
-   It provides a useful basis for signal analysis, anomaly detection,
    and fault diagnosis.

The dataset is not, by itself, a complete source for every proposed
capability. In particular, the initial project must not assume it can
support a validated RUL model.

### 4.2 CWRU Bearing Dataset --- possible secondary sanity check

Official page: https://engineering.case.edu/bearingdatacenter/welcome

The dataset includes normal and seeded-fault bearing measurements. It is
widely used in bearing classification research.

Discussion conclusion: it may be useful later as a sanity-check
benchmark, but high accuracy on CWRU alone is weak evidence of
generalization because many benchmark settings are heavily studied and
can be comparatively easy for established methods.

### 4.3 NASA IMS Bearing Dataset --- possible future RUL extension

Official page: https://data.nasa.gov/dataset/ims-bearings

It was identified as a possible future source for degradation and
prognostics work. It is not required for the first MVP.

### 4.4 Paderborn run-to-failure dataset --- deferred

Reference: https://zenodo.org/records/10868257

A separate run-to-failure resource was identified as a possible advanced
RUL dataset. The reported download size and access details were
challenged during review and should be verified directly from the
official source before planning any download. It is not part of the
initial implementation.

### 4.5 MIMII --- possible future acoustic extension

Reference: https://zenodo.org/records/3384388

MIMII contains machine-sound data for categories such as valves, pumps,
fans, and slide rails. It may be relevant to a future acoustic
anomaly-detection extension, but it is not a primary dataset for the
bearing-focused MVP.

### 4.6 Dataset strategy agreed in principle

-   Paderborn first.
-   Avoid downloading multiple large datasets before the primary dataset
    is audited.
-   Consider CWRU later as a sanity check.
-   Consider NASA IMS later for RUL research.
-   Treat other datasets as optional extensions, not prerequisites.

## 5. Critical Dataset and Evaluation Lessons

A major technical point from the review was the risk of **data
leakage**.

Bearing recordings can be segmented into many windows, sometimes
overlapping. If windows from the same bearing are randomly distributed
across training and test partitions, the model may effectively see
highly related samples in both sets. This can inflate reported
performance and fail to measure generalization to a new bearing.

Therefore:

-   Split by bearing identity, not by random signal windows.
-   Keep windows from a bearing together within the relevant partition.
-   Document the split and operating conditions.
-   Avoid fitting preprocessing or feature-selection steps on held-out
    data.
-   Report per-class and per-condition performance where possible.

Another important experiment is the generalization gap between
artificially damaged bearings and real-damage bearings. Models may
perform differently across these categories. This should be investigated
and reported as a finding, not hidden.

## 6. Scope Correction: From General Monitoring to a Bearing MVP

The original README concept included broader industrial monitoring
language, such as multiple machines and fields such as temperature and
pressure.

The dataset discussion revealed a mismatch: the Paderborn dataset is
based on high-frequency waveform recordings from individual test
bearings, including vibration and motor current. It does not justify
claiming that the first implementation monitors arbitrary machine fleets
or has pressure measurements.

The scope was therefore reframed:

### Long-term vision

A multi-agent industrial predictive-maintenance and fault-investigation
platform that can eventually extend across machine types.

### Initial implementation

A bearing-focused MVP using Paderborn, with vibration and motor-current
analysis where available.

This narrows the first use case without abandoning the long-term
multi-machine vision. It also retains multi-sensor analysis within the
initial bearing use case.

### Consequences for project wording

-   "Fleet" should not imply a real industrial fleet. In the MVP, a set
    of test bearings may be treated as individual monitored assets for
    demonstration.
-   "Live monitoring" should be described as simulated signal replay
    unless a genuine live source is integrated.
-   Do not list pressure, temperature, or other channels unless they are
    actually present in the selected data.
-   Monitoring should be described as window-based waveform processing
    and feature extraction.
-   Do not imply real plant integration or industrial deployment.

## 7. Classical ML and Deep-Learning Plan

The revised baseline plan is:

### Isolation Forest

Use as an unsupervised anomaly-detection baseline. It can help identify
feature windows that differ from the learned reference distribution.

### XGBoost

Use for supervised classification when reliable labels are available. It
is not an unsupervised anomaly detector, so its task and evaluation
should be kept distinct from Isolation Forest.

### 1D CNN or autoencoder

Choose one initial deep-learning approach after the dataset audit:

-   1D CNN for waveform-based supervised classification; or
-   Autoencoder for learning normal signal patterns and investigating
    reconstruction-based anomaly detection.

The deep-learning model should be compared against the appropriate
classical baseline on a fair, leakage-resistant evaluation split.
Different tasks should not be compared using one undifferentiated
accuracy number.

## 8. LangGraph Should Be Introduced Early

The first development plan placed multi-agent orchestration relatively
late. The review recommended creating a thin LangGraph skeleton early
because orchestration is an important part of the project's identity and
portfolio demonstration.

The revised approach is to:

-   Create the graph early.
-   Use stub or placeholder nodes where components are not yet
    implemented.
-   Replace stubs with real components as they are developed.
-   Clearly label simulated, experimental, validated, and unavailable
    outputs.
-   Never present a placeholder node as a functioning intelligent agent.

A conceptual initial workflow is:

``` text
Signal Input / Simulated Replay
             |
             v
      Data Validation
             |
             v
     Signal Processing
             |
             v
    Anomaly Detection
             |
             v
        Diagnosis
             |
             v
   RAG Evidence Retrieval
             |
             v
   Investigation / Reporting
             |
             v
       Human Review
```

The graph can later grow to include additional specialist agents,
branching, evidence requests, and review loops.

## 9. RAG and Evidence-Grounded Reporting

The first RAG corpus should be small and focused on bearing-related
documentation.

Potential sources include:

-   Bearing manufacturer manuals and technical documents.
-   Bearing failure-mode and troubleshooting references.
-   Maintenance and inspection guidance.
-   Dataset documentation and label definitions.

The reporting layer should separate:

1.  **Observations:** measurements, signal characteristics, data-quality
    findings, and retrieved source evidence.
2.  **Predictions:** model outputs, anomaly scores, and predicted fault
    categories.
3.  **Hypotheses:** possible explanations that require inspection or
    confirmation.
4.  **Limitations:** uncertainty, missing inputs, unsupported claims,
    and dataset constraints.

The system should preserve document references so that users can trace
the evidence behind an investigation.

## 10. Maintenance Feedback Loop: Important Limitation

The original vision included using past investigations and maintenance
outcomes as structured feedback.

The review correctly identified that public datasets do not provide
genuine engineer-confirmed maintenance outcomes for this project.

The agreed handling is:

-   A demonstration may include synthetic maintenance records.
-   Synthetic records must be explicitly labelled as synthetic.
-   They must not be represented as real field outcomes.
-   The schema can demonstrate how inspections, maintenance actions,
    replaced parts, and outcomes would be recorded.
-   A real feedback loop requires verified maintenance records from an
    actual operational context.

## 11. Keep Risk, Severity, Anomaly, and RUL Separate

The discussions identified a need to avoid treating several different
concepts as interchangeable:

-   Anomaly score measures deviation from a reference pattern.
-   Fault prediction estimates a known fault class.
-   Failure probability requires a defined prediction horizon, outcome
    data, and calibration.
-   Severity represents consequence or seriousness and needs an
    engineering basis.
-   RUL estimates remaining useful life and requires suitable
    degradation/run-to-failure data and a defensible target.

An anomaly score must not be relabelled as a failure probability or RUL
estimate.

## 12. Safety and Project Claims

The project is a decision-support and investigation system, not an
autonomous industrial controller.

It should:

-   Avoid direct control of safety-critical equipment.
-   Avoid automatic execution of consequential maintenance actions.
-   Keep qualified human review in the loop.
-   Show evidence, uncertainty, and limitations.
-   Avoid claiming production readiness or industry readiness before
    real-world validation.

Subjective project scores, such as an unmeasured numerical quality
rating, should not be included as evidence of project maturity.

A more accurate description is that the project aims to be an
**industry-style engineering portfolio project**, built with
reproducible experiments, transparent limitations, and careful
evaluation.

## 13. Revised Development Sequence

The combined path from the discussions is:

1.  Audit the Paderborn dataset and document channels, labels,
    identities, and operating conditions.
2.  Build data-quality validation and preprocessing.
3.  Establish bearing-level train/validation/test splits.
4.  Implement feature extraction and an Isolation Forest
    anomaly-detection baseline.
5.  Implement XGBoost for supervised classification.
6.  Implement one 1D CNN or autoencoder and compare it fairly with the
    relevant baseline.
7.  Establish the LangGraph skeleton early and progressively connect
    real components.
8.  Build a focused bearing-document RAG component.
9.  Generate investigation reports that separate observations,
    predictions, hypotheses, and limitations.
10. Add simulated signal replay and a demonstration interface if useful.
11. Consider future extensions such as CWRU sanity checks, NASA
    IMS-based RUL research, more machine types, and verified
    maintenance-history integration.

## 14. Current Decisions and Working Assumptions

The current direction is:

-   Retain the broad multi-machine industrial AI vision.
-   Make the first MVP bearing-specific.
-   Use Paderborn as the only primary dataset at the start.
-   Use vibration and motor-current waveforms where available.
-   Perform a dataset audit before model development.
-   Split data by bearing identity.
-   Establish Isolation Forest and XGBoost baselines.
-   Add one deep-learning approach for a fair comparison.
-   Start a thin LangGraph skeleton early.
-   Add focused RAG over bearing documents.
-   Label synthetic maintenance cases as synthetic.
-   Separate observations, predictions, hypotheses, anomaly scores,
    risk, severity, and RUL.
-   Keep human review and safety boundaries explicit.
-   Avoid industry-ready or production-ready claims.

These are the working decisions captured from the discussion. They
should be revisited only when dataset inspection or experimental
evidence gives a concrete reason to change them.

## 15. Open Questions for the Next Work Sessions

1.  Which Paderborn recordings and operating conditions should be
    included in the first experiment?
2.  What exact label mapping will be used for anomaly detection and
    supervised classification?
3.  What window length, overlap, and signal preprocessing are
    appropriate for the selected recordings?
4.  What bearing-identity split is feasible while retaining adequate
    representation of the target classes?
5.  Should the first deep-learning experiment be a 1D CNN or an
    autoencoder, based on the task and dataset audit?
6.  Which small, credible bearing-document corpus should be used for the
    first RAG prototype?
7.  What output schema should every LangGraph node follow so that
    provenance, status, confidence, and limitations are explicit?
8.  What simple interface best demonstrates the workflow without
    distracting from model evaluation?

------------------------------------------------------------------------

## 16. Overall Project Positioning

The project should be presented as:

> An intelligent, LangGraph-orchestrated predictive-maintenance and
> fault-investigation prototype, initially focused on rolling-element
> bearings. It combines signal-processing and machine-learning methods
> with evidence retrieval and structured reporting. The first
> implementation uses the Paderborn University Bearing Dataset,
> evaluates generalization with bearing-level data splits, and treats
> simulated streaming and maintenance records transparently. The
> architecture is designed for future extension to additional industrial
> machine types.

This wording reflects the current scope without claiming capabilities
that have not yet been implemented or validated.
