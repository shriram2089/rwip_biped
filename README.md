# Reaction-Wheel Biped for Uneven Terrain Navigation

**Underactuated Robotics | Model Predictive Control | Centroidal Dynamics | MuJoCo**

**January – March 2026**  
ASPIRE Lab, IIT Hyderabad

<p align="center">
  <img src="./pics/Screenshot from 2025-12-30 03-57-31.png" width="85%" />
</p>

<p align="center">
  <i>Reaction-wheel-assisted knife-edge biped in the MuJoCo simulation environment.</i>
</p>

## Overview

This project investigates momentum-based stabilization and dynamic locomotion of an underactuated bipedal robot equipped with a torso-mounted reaction wheel.

Unlike conventional bipeds that rely on finite-area foot contacts to generate stabilizing moments, the proposed robot employs knife-edge feet with line contacts, limiting its ability to regulate sagittal-plane dynamics through conventional foot-based stabilization.

A reaction wheel provides an additional mechanism for angular momentum regulation, enabling dynamic balance and stable locomotion over uneven terrain.

The control framework combines gait generation, joint-level feedback control, and model predictive control (MPC) for reaction-wheel torque allocation.

---

## Research Objectives

- Investigate the dynamics of underactuated bipeds with knife-edge foot contacts.
- Exploit reaction-wheel actuation for sagittal-plane stabilization.
- Develop predictive control strategies for angular momentum regulation.
- Achieve stable walking across flat and uneven terrain.
- Evaluate locomotion performance with and without reaction-wheel stabilization.

---

## Robot Architecture

The robotic platform consists of:

- Five-link articulated bipedal structure.
- Actuated hip and knee joints.
- Zero-width knife-edge feet with line-contact geometry.
- Torso-mounted reaction wheel for pitch stabilization.
- Floating-base nonlinear rigid-body dynamics.
- MuJoCo-based contact and terrain interaction models.

The reaction wheel exchanges angular momentum with the robot body, providing corrective torque without relying on a conventional ankle actuator.

---

## Control Framework

### 1. Gait Generation

- Reduced-order locomotion modeling.
- Periodic stance and swing phase coordination.
- Reference foot trajectory generation.
- Joint-space reference tracking.
- Swing-foot clearance for terrain traversal.

### 2. Reaction-Wheel Stabilization

The reaction wheel is used to regulate torso pitch and counteract destabilizing moments during locomotion.

The underlying momentum exchange follows

$$
\tau_{\mathrm{body}} = -\tau_{\mathrm{RW}}
$$

where $\tau_{\mathrm{RW}}$ is the torque applied to the reaction wheel.

This mechanism enables active attitude correction during walking and contact transitions.

### 3. Model Predictive Control

A reduced-order, adaptive time-step MPC framework is developed for reaction-wheel torque allocation.

The controller aims to:

- Minimize torso pitch deviation.
- Regulate centroidal angular momentum.
- Maintain stable gait tracking.
- Account for actuator limitations.
- Improve disturbance rejection during locomotion.

The repository also contains experimental implementations of sampling-based predictive control using the Cross-Entropy Method (CEM).

### 4. Joint-Level Control

Low-level feedback controllers track desired hip and knee trajectories while coordinating with reaction-wheel stabilization.

PID and LQR implementations are included as alternative and developmental control approaches.

---

## Simulation and Evaluation

The control framework is evaluated in MuJoCo using nonlinear rigid-body dynamics and contact interactions.

Evaluation scenarios include:

- Static balancing.
- Forward walking.
- External disturbance rejection.
- Ramp traversal.
- Stair traversal.
- Locomotion without reaction-wheel stabilization.

### Reported Results

| Performance Metric | Result |
|--------------------|--------|
| Torso pitch deviation during walking | < 2° |
| Traversable terrain height variation | Approximately 5–8% of leg length |
| Fall-rate reduction | > 60% relative to the no-reaction-wheel baseline |
| Validation environment | MuJoCo simulation |

The results demonstrate the potential of momentum-based stabilization for improving locomotion robustness in underactuated robotic systems with limited foot contact.

---

## Simulation Demo

[View reaction-wheel biped MPC demonstration](./rw_biped_MPC.webm)

---

## Repository Structure

```text
rwip_biped/
├── final/                         # Final implementations
├── OC/                            # Control experiments
├── pics/                          # Simulation images
├── plots1/                        # Experimental plots
├── plots2/
├── plots2_noRW/                   # No-reaction-wheel baseline
├── plots3/
├── plots_test/
├── rwip_*.xml                     # MuJoCo robot and environment models
├── *.stl                          # Robot geometry
├── lqr_*.m                        # MATLAB LQR implementations
├── lqr_*.py                       # LQR-based control experiments
├── pid_*.py                       # PID-based control experiments
├── mjpc_balance_humanoid_gait.py   # Sampling-based predictive control
├── rw_biped_MPC.webm              # Simulation demonstration
├── LICENSE
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/shriram2089/rwip_biped.git
cd rwip_biped
```

Create a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the core dependencies:

```bash
pip install mujoco numpy scipy matplotlib pynput
```

Individual experimental controllers may require additional dependencies.

### Running a Simulation

To launch the experimental sampling-based predictive controller:

```bash
python mjpc_balance_humanoid_gait.py
```

The repository contains multiple robot models and controller implementations for different stages of development and evaluation.

---

## Software Stack

| Component | Technology |
|-----------|------------|
| Physics Simulation | MuJoCo |
| Robot Modeling | MJCF / XML |
| Programming | Python, MATLAB |
| Predictive Control | MPC, Sampling-Based MPC |
| Feedback Control | LQR, PID |
| Numerical Computing | NumPy, SciPy |
| Visualization | Matplotlib |
| Robot Geometry | STL |

---

## Key Technical Contributions

- Dynamic modeling of an underactuated knife-edge biped.
- Reaction-wheel-assisted angular momentum regulation.
- Predictive torque allocation for dynamic stabilization.
- Integration of gait generation and feedback control.
- Uneven-terrain locomotion using limited foot-contact geometry.
- Comparative evaluation against a no-reaction-wheel baseline.

---

## Research Context

This project was conducted as part of undergraduate research on the dynamics and control of legged robotic systems at the ASPIRE Lab, Indian Institute of Technology Hyderabad.

**Author:** Shriram Hari  
**Advisor:** Prof. R. Prasanth Kumar

---

## License

This repository is distributed under the GNU General Public License v3.0. See [LICENSE](./LICENSE) for details.
