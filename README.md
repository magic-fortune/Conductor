<p align="center">
  <img src="assets/banner.svg" alt="Conductor banner" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-0F172A?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/OpenAI-Responses%20API-0B3B4A?style=for-the-badge&logo=openai&logoColor=white" alt="OpenAI Responses API">
  <img src="https://img.shields.io/badge/Chevron-closed%20loop-0E7490?style=for-the-badge" alt="Chevron closed loop">
  <img src="https://img.shields.io/badge/Flux%20Crosstalk-compensation-C97A08?style=for-the-badge" alt="Flux crosstalk compensation">
</p>

<p align="center">
  <strong>Conductor</strong> is a hardware-facing closed-loop orchestration system for superconducting quantum processor calibration.<br>
  It turns calibration into a bounded prediction-and-decision workflow: the agent proposes candidates and actions from structured physical summaries, while deterministic tools score, snap, validate, and log every accepted update.
</p>

<p align="center">
  <a href="#motivation">Motivation</a> ·
  <a href="#method">Method</a> ·
  <a href="#calibration-tasks">Calibration Tasks</a> ·
  <a href="#results">Results</a> ·
  <a href="#result-figures">Result Figures</a>
</p>

## Motivation

Superconducting calibration is not just a one-shot fitting problem. A controller must decide what to measure next, whether to refine or recover the search region, and when the available evidence is strong enough to accept a calibration update.

<p align="center">
  <img src="assets/paper-figures/fig1-motivation-overview.png" alt="Motivation overview" width="92%">
  <br>
  <sub><strong>Motivation.</strong> Sequential calibration as a hardware-facing prediction-and-decision problem.</sub>
</p>

## Method

Conductor is designed around a simple deployment principle: an LLM-based agent may guide the calibration workflow, but it does not directly commit physical calibration parameters. Each round follows a hardware-facing contract:

<p align="center">
  <img src="assets/paper-figures/fig2-system-overview.png" alt="System overview" width="92%">
  <br>
  <sub><strong>System overview.</strong> Acquisition, deterministic analysis, bounded prediction-and-decision, validation, fallback, and trace logging.</sub>
</p>

| Stage                  | What Happens                                                                                                              |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Acquisition            | Selects a bounded sweep, local window, or sparse query under the current budget.                                          |
| Deterministic analysis | Converts raw measurements into ridge summaries, candidate rankings, residuals, confidence checks, and hard-gate outcomes. |
| Prediction + decision  | Proposes a bounded calibration candidate and chooses the next legal workflow action.                                      |
| Validation             | Snaps the proposal to an admissible point or line, rescoring it before acceptance.                                        |
| Trace logging          | Records evidence, summaries, proposals, decisions, fallback status, budget, and accepted candidates.                      |

This separation makes Conductor auditable: accepted amplitudes, durations, crosstalk slopes, and compensation lines remain traceable to deterministic evidence rather than free-form model text.

## Calibration Tasks

Conductor is evaluated on two complementary superconducting calibration geometries.

| Task                              | Goal                                                                     | Conductor Behavior                                                                                                                                                    |
| --------------------------------- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Chevron operating-point selection | Select a robust amplitude-duration point on a Chevron response surface.  | Uses fixed-depth hierarchical refinement, ridge-aware candidate pools, plateau and boundary checks, and verification-style local narrowing.                           |
| Flux-crosstalk compensation       | Estimate a slope-offset compensation line from a bias-frequency surface. | Extracts a ridge, seeds a line hypothesis, evaluates local slope-offset grids, and keeps the loop open when residual structure suggests another refinement is useful. |

The two tasks share the same orchestration contract but use task-specific deterministic analyzers, candidate construction, scoring terms, and stopping rules.

## Results

Across 94 hardware deployment instances, Conductor improves accepted calibration quality relative to the strongest operational baselines while preserving deterministic validation of final parameters.

### Overall Performance

| Method             | ChevronScore ↑ | Chevron HardPass ↑ | FluxScore ↑ | Flux HardPass ↑ | Crosstalk Magnitude ↓ |
| ------------------ | -------------: | -----------------: | ----------: | --------------: | --------------------: |
| Heuristic          |          77.53 |              0.667 |       42.52 |           0.350 |                 0.128 |
| Local mutation     |          78.53 |              0.778 |       44.80 |           0.325 |                 0.116 |
| Hill climbing      |          75.61 |              0.648 |       46.64 |           0.325 |                 0.105 |
| Coordinate descent |          78.17 |              0.722 |       45.83 |           0.325 |                 0.110 |
| Gradient descent   |          77.78 |              0.741 |       52.98 |           0.425 |                 0.103 |
| Momentum descent   |          77.42 |              0.741 |       52.98 |           0.425 |                 0.103 |
| **Conductor**      |      **92.28** |          **1.000** |   **56.83** |       **0.450** |             **0.070** |

### Instance-Level Comparison

| Deployment           |  Win |  Tie | Loss |      Mean Score Gap |
| -------------------- | ---: | ---: | ---: | ------------------: |
| Surface search       |   54 |    0 |    0 | +11.60 ChevronScore |
| Parameter estimation |   27 |    1 |   12 |   +1.8905 FluxScore |

## Result Figures

### Robustness Under Perturbations

<p align="center">
  <img src="assets/paper-figures/fig4-perturbation-robustness.png" alt="Perturbation robustness" width="92%">
  <br>
  <sub><strong>Robustness.</strong> Relative score changes under controlled anomalous perturbations after calibration.</sub>
</p>

### Budget And Generalization

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/paper-figures/fig5-budget-efficiency.png" alt="Budget efficiency" width="100%"><br>
      <sub><strong>Budget</strong>: threshold-reaching behavior under the calibration budget.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/paper-figures/fig6-generalization-heatmap.png" alt="Generalization heatmap" width="100%"><br>
      <sub><strong>Generalization</strong>: normalized performance across evaluation regimes.</sub>
    </td>
  </tr>
</table>

### Trace Case Studies

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/paper-figures/fig7-chevron-case.png" alt="Chevron case study" width="100%"><br>
      <sub><strong>Chevron</strong>: representative window refinement trace.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/paper-figures/fig8-flux-case.png" alt="Flux case study" width="100%"><br>
      <sub><strong>Flux</strong>: representative slope-offset refinement trace.</sub>
    </td>
  </tr>
</table>
