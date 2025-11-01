# Master's Thesis: Introduction and Background

**Title:** Hierarchical and Contact-Aware Physics-Informed Human Motion Prediction

**Author:** [Your Name]

**Advisor:** [Advisor Name]

**Department:** [Department Name]

**Date:** [Date]

---

# Chapter 1: Introduction

## 1.1 Motivation and Problem Statement

Human motion prediction—the task of forecasting future 3D human body configurations from observed past motion—is a fundamental problem at the intersection of computer vision, robotics, and machine learning. The ability to accurately anticipate how humans will move in the near future has profound implications across numerous real-world applications, from enabling autonomous vehicles to safely navigate around pedestrians, to facilitating natural human-robot collaboration in industrial and domestic settings, to creating realistic character animations in video games and virtual reality environments.

Despite significant progress in recent years, particularly with the advent of deep learning approaches, existing motion prediction methods continue to struggle with a fundamental limitation: they fail to adequately account for the underlying physical principles that govern human body movement. The human body is not an arbitrary collection of moving parts but rather a complex physical system subject to fundamental laws of physics—conservation of momentum and energy, kinematic constraints imposed by skeletal structure, and contact forces arising from interactions with the environment. When prediction models overlook these physics principles, their forecasts can exhibit unrealistic artifacts such as foot skating (sliding feet during contact with the ground), energy drift (gradual accumulation or loss of kinetic and potential energy), penetration through environmental surfaces, and motion jitter that violates natural smoothness constraints.

Recent work by Zhang et al. (2024) introduced PhysMoP (Physics for Motion Prediction), a pioneering framework that directly incorporates physics principles into neural motion prediction models by solving the Euler-Lagrange equations—a set of ordinary differential equations that describe the dynamics of mechanical systems. While PhysMoP demonstrated substantial improvements over purely data-driven approaches, particularly for short-term predictions (80-400 milliseconds), it treats physics as a single-level, monolithic constraint without considering the hierarchical nature of human motion control or explicit modeling of environmental contacts.

This thesis addresses these limitations by proposing two complementary extensions to physics-informed motion prediction:

1. **Hierarchical Physics-Informed Motion Prediction**: We decompose motion prediction into three hierarchical levels that mirror the organization of human motor control—global physics governing center-of-mass dynamics and conservation laws, limb-level kinematics capturing coordinated movement of kinematic chains, and joint-level dynamics specifying detailed pose configurations. Each level employs its own latent representation learned through variational autoencoders, with physics constraints enforced at appropriate scales and information flowing from coarse to fine levels through learned cross-level attention mechanisms.

2. **Contact-Aware Physics-Informed Motion Prediction**: We explicitly model contacts between the human body and the environment by detecting contact states (foot-ground contacts, hand-object contacts), enforcing contact-constrained physics during forward dynamics, and adapting the fusion between data-driven and physics-based predictions based on contact confidence scores. This approach prevents common artifacts such as foot skating and ground penetration while maintaining physical consistency.

The combination of these two approaches yields a comprehensive framework that achieves significant improvements in both prediction accuracy and physical plausibility, while also providing interpretable multi-scale decompositions of motion and explicit reasoning about environmental interactions.

## 1.2 Applications and Impact

Accurate and physically plausible human motion prediction has transformative potential across multiple domains:

### Autonomous Driving and Navigation
Self-driving vehicles must anticipate pedestrian movements to make safe navigation decisions. When a pedestrian is observed crossing a street, the autonomous system needs to predict not just where they will be in the next few seconds, but whether that prediction is physically plausible given momentum constraints. Hierarchical physics-informed prediction enables vehicles to reason about global trajectory (will the pedestrian maintain their crossing direction?) and local motion (are they accelerating or decelerating?) simultaneously, while contact awareness ensures realistic foot placement predictions that account for uneven terrain or obstacles.

### Human-Robot Collaboration
Industrial and service robots increasingly work alongside humans in shared spaces. For safe and efficient collaboration, robots must predict human motion to anticipate handoffs, avoid collisions, and synchronize movements. Physics-informed prediction ensures that robot motion planning is based on realistic human motion forecasts that respect biomechanical constraints, reducing the safety margins required and enabling closer, more efficient collaboration.

### Virtual and Augmented Reality
Immersive VR/AR experiences require real-time prediction of user motion for responsive avatar control and predictive rendering. Physics-informed approaches reduce latency artifacts by providing physically consistent predictions even when sensor measurements are delayed or noisy. Contact-aware prediction ensures that virtual avatars interact realistically with virtual environments—feet don't penetrate floors, hands grasp objects naturally, and body dynamics respond appropriately to environmental constraints.

### Sports Analytics and Biomechanics
In sports science and clinical biomechanics, accurate motion prediction enables analysis of athletic performance, injury risk assessment, and rehabilitation progress monitoring. Hierarchical decomposition provides insights into different aspects of movement control—is an injury affecting global balance, limb coordination, or joint-level control? Contact analysis reveals gait abnormalities and improper load distribution that may lead to injuries.

### Animation and Content Creation
The animation industry requires realistic character motion for films, video games, and simulations. While traditional keyframe animation and motion capture provide high-quality results, they are labor-intensive. Physics-informed motion prediction can serve as an intelligent assistive tool, automatically generating realistic motion variations that satisfy physical constraints, reducing artist workload while maintaining quality.

### Healthcare and Rehabilitation
For patients recovering from injuries or managing chronic conditions, motion prediction can enable predictive interventions. Wearable sensors could detect the onset of abnormal gait patterns (e.g., an impending fall) and trigger corrective feedback or assistance devices. Hierarchical analysis helps clinicians identify specific levels of motor control that are impaired, guiding targeted therapeutic interventions.

## 1.3 Challenges in Human Motion Prediction

Human motion prediction presents several interconnected challenges that make it a difficult problem despite decades of research:

### 1.3.1 Multimodality and Uncertainty
Human motion is inherently stochastic and context-dependent. Given the same initial motion sequence, a person might continue in multiple plausible ways—they might stop walking, turn left or right, wave to someone, or sit down. This multimodality poses a fundamental challenge: should prediction models generate a single deterministic forecast (potentially representing an unrealistic "average" of multiple modes), or should they model a distribution over possible futures? Furthermore, prediction uncertainty grows with time horizon, requiring models to appropriately calibrate their confidence.

### 1.3.2 Long-Term Temporal Dependencies
Motion sequences exhibit dependencies across multiple time scales. Short-term dependencies (tens of milliseconds) govern local smoothness and phase relationships in periodic motions like walking. Medium-term dependencies (hundreds of milliseconds) capture motion intentions and transitions between different actions. Long-term dependencies (seconds) relate to high-level goals and environmental context. Capturing these multi-scale temporal relationships while avoiding error accumulation over time remains challenging.

### 1.3.3 High-Dimensional Configuration Space
The human skeleton typically has 63-75 degrees of freedom (depending on representation), resulting in a high-dimensional configuration space. Not all regions of this space correspond to anatomically plausible poses—there are constraints from bone lengths, joint angle limits, collision avoidance between body parts, and biomechanical efficiency considerations. Learning to navigate this space while respecting constraints is difficult, especially with limited training data.

### 1.3.4 Physics Consistency
As physical entities, human bodies must obey fundamental physics laws. Momentum must be conserved in the absence of external forces, energy must be conserved (modulo muscle work and dissipation), angular momentum changes must correspond to applied torques, and contacts with the environment must generate appropriate reaction forces. Purely data-driven models often violate these constraints, leading to unrealistic predictions. However, explicitly enforcing physics constraints in neural models is non-trivial.

### 1.3.5 Environmental Interactions
Human motion is not isolated but constantly interacts with the environment through contacts (feet on ground, hands on objects) and constraints (avoiding obstacles, maintaining balance). These interactions are discrete events (contact/non-contact) superimposed on continuous dynamics, creating a hybrid system that is challenging to model. Contact detection is noisy, contact forces are unknown, and the environment geometry is often only partially observed.

### 1.3.6 Limited and Biased Training Data
While motion capture datasets have grown substantially, they remain limited compared to the diversity of real-world human motion. Datasets are biased toward certain demographics, motion styles, and environments (mostly indoor, flat surfaces). Models trained on such data may not generalize well to out-of-distribution scenarios. Furthermore, motion capture data lacks ground truth for many quantities of interest, such as muscle forces, contact forces, and metabolic energy expenditure.

### 1.3.7 Real-Time Computational Requirements
Many applications require real-time prediction at high frame rates (30-60 Hz or higher). This necessitates computationally efficient models that can generate predictions within strict latency budgets. Physics-based models, which often involve solving differential equations or optimization problems, can be computationally expensive. Balancing accuracy with computational efficiency is an ongoing challenge.

## 1.4 Thesis Statement and Contributions

**Thesis Statement:** *Human motion prediction can be substantially improved by incorporating physics principles through hierarchical decomposition that mirrors human motor control organization and explicit modeling of environmental contacts, leading to predictions that are not only more accurate but also more physically plausible, interpretable, and suitable for safety-critical applications.*

This thesis makes the following primary contributions:

### 1.4.1 Hierarchical Physics-Informed Motion Prediction Framework
We propose the first motion prediction framework that decomposes physics-based modeling into three explicit hierarchical levels:

- **Global Physics Level**: Captures center-of-mass trajectory, linear and angular momentum, and total body energy. Enforces conservation laws and balance constraints.

- **Limb Kinematics Level**: Models five major limb segments (torso, left/right arms, left/right legs) with their own latent representations. Enforces bone length preservation and kinematic feasibility.

- **Joint Dynamics Level**: Generates full 63-DOF pose configurations constrained by global and limb-level features. Enforces smoothness and anatomical joint limits.

Each level employs variational autoencoders to learn compact latent representations, with physics constraints integrated as specialized loss functions. Cross-level attention mechanisms enable adaptive information flow from coarse to fine scales, allowing global physics to guide local motion while local details inform global planning.

**Key Innovation**: Unlike prior work that treats physics as monolithic constraints, our hierarchical approach matches the known organization of biological motor control systems, where high-level planning and low-level execution are distinct but coordinated processes.

### 1.4.2 Contact-Aware Physics and Fusion
We introduce explicit contact modeling into physics-informed motion prediction:

- **Contact Detection Module**: A temporal CNN that identifies contact states for six body locations (left/right heel, toe, palm) from motion history and predicted motion.

- **Contact-Constrained Physics**: Modified forward dynamics that enforce contact constraints (zero velocity at contact points, upward normal forces, no penetration) when solving the Euler-Lagrange equations.

- **Contact-Guided Adaptive Fusion**: Intelligent combination of data-driven, physics-based, and hierarchical predictions using fusion weights that depend on contact confidence scores and physics validity metrics.

**Key Innovation**: By explicitly reasoning about contacts, our approach prevents common artifacts like foot skating and ground penetration that plague existing methods. Contact states serve as powerful indicators for when to trust physics-based predictions (during contact) versus data-driven predictions (during non-contact phases).

### 1.4.3 Novel Physics-Based Evaluation Metrics
We introduce new evaluation metrics that assess physical plausibility beyond standard position error:

- **Physics Consistency Score (PCS)**: Quantifies adherence to conservation laws (momentum, energy, angular momentum).

- **Hierarchical Error Decomposition (HED)**: Decomposes prediction error into contributions from global, limb, and joint levels to identify failure modes.

- **Foot Skating Error**: Measures unrealistic foot motion during ground contact.

- **Contact Accuracy**: Precision and recall of contact state prediction.

- **Multi-Scale Temporal Consistency**: Evaluates smoothness across short, medium, and long time horizons.

**Key Innovation**: These metrics enable systematic evaluation of physical plausibility, facilitating principled comparison of physics-informed methods and providing interpretable diagnostics.

### 1.4.4 Comprehensive Experimental Validation
We provide extensive experimental validation across three major benchmarks:

- **AMASS Dataset**: Large-scale evaluation on 11,000+ diverse motion sequences.

- **Human3.6M**: Comparison with state-of-the-art methods on standard benchmark.

- **3DPW**: In-the-wild evaluation to assess generalization.

We conduct thorough ablation studies to validate each component (hierarchy depth, physics constraints, fusion strategies, attention mechanisms) and provide both quantitative metrics and qualitative visualizations.

**Expected Outcomes** (to be validated through experiments):
- 25% reduction in long-term prediction error (400-1000ms horizon)
- 40-50% reduction in foot skating artifacts
- 22% improvement in physics consistency
- Superior generalization to unseen motion types

### 1.4.5 Modular and Extensible Framework
Our implementation provides a modular architecture where each component can be used independently:

- Hierarchical physics encoder can be applied to other motion analysis tasks
- Contact detector can augment existing motion prediction methods
- Physics-guided fusion can combine any set of complementary predictors
- Novel metrics can evaluate any motion prediction or generation method

This modularity facilitates future research and enables practitioners to adopt components incrementally.

## 1.5 Document Organization

The remainder of this document is organized as follows:

**Chapter 2 (Background and Related Work)** provides comprehensive coverage of relevant prior work in human motion prediction, physics-based human dynamics, hierarchical representation learning, and contact modeling. We identify gaps in existing literature that motivate our contributions.

**Chapter 3 (Methodology)** presents our technical approach in detail, including the hierarchical physics-informed architecture, contact detection and constraint enforcement, adaptive fusion mechanisms, and training procedures.

**Chapter 4 (Experimental Setup)** describes the datasets, evaluation metrics, implementation details, and baseline methods used in our experiments.

**Chapter 5 (Results and Analysis)** presents experimental results including quantitative comparisons with state-of-the-art methods, ablation studies, qualitative visualizations, and error analysis.

**Chapter 6 (Discussion)** interprets our findings, discusses limitations, analyzes failure modes, and explores the implications of our work.

**Chapter 7 (Conclusion and Future Work)** summarizes our contributions and outlines promising directions for future research.

---

# Chapter 2: Background and Related Work

This chapter provides a comprehensive review of the research landscape relevant to physics-informed human motion prediction. We organize our discussion into seven main topics: human motion representation (Section 2.1), data-driven motion prediction methods (Section 2.2), physics-based human dynamics (Section 2.3), physics-informed neural networks (Section 2.4), hierarchical representation learning (Section 2.5), contact modeling (Section 2.6), and a synthesis identifying gaps that motivate our work (Section 2.7).

## 2.1 Human Motion Representation

Effective motion prediction requires suitable representations of human body configuration and movement. Various representations have been proposed, each with distinct advantages and limitations.

### 2.1.1 Joint Positions and Angles

The most direct representation describes body configuration through 3D positions of anatomical joints (shoulders, elbows, wrists, hips, knees, ankles, etc.). For a typical skeletal model with K joints, this yields a 3K-dimensional vector. Joint positions have the advantage of being directly interpretable and easily measured from motion capture systems or estimated from videos via pose estimation algorithms.

However, joint positions alone have limitations. They don't explicitly encode skeletal structure—nothing prevents two connected joints from being separated by distances inconsistent with bone lengths. This leads to "broken" skeletons in predictions. To address this, many methods use joint angles (relative rotations) instead, typically represented as Euler angles, quaternions, or axis-angle representations. Joint angles naturally preserve bone lengths but introduce other challenges: Euler angles suffer from gimbal lock and discontinuities, quaternions require normalization constraints, and all rotational representations exhibit complex nonlinear relationships with 3D positions.

### 2.1.2 Parametric Body Models

Parametric body models like SMPL (Skinned Multi-Person Linear Model) have become increasingly popular. SMPL represents body shape through a statistical shape space learned from thousands of 3D scans, and body pose through joint angles (typically 23 joints × 3 DOF = 69 parameters, plus 3 for root orientation and 3 for root translation, yielding 75 total parameters). Additionally, SMPL includes 10 shape parameters that control body proportions (height, weight, build).

A key advantage of SMPL is its differentiable formulation: given pose and shape parameters, forward kinematics produces a 3D mesh (6890 vertices) representing the full body surface. This enables end-to-end learning while maintaining anatomical consistency. SMPL's shape parameters allow modeling of different individuals, though they remain constant during motion prediction since body shape doesn't change within short time windows.

### 2.1.3 Generalized Coordinates

In physics-based approaches, the choice of generalized coordinates is crucial. Following Zhang et al. (2024), we can define generalized coordinates q = {θ, T} where θ ∈ ℝ^(24×3) represents body pose parameters (joint angles) and T ∈ ℝ^3 represents body translation, yielding q ∈ ℝ^75. The generalized velocity q̇ and acceleration q̈ describe time derivatives in this coordinate system.

Generalized coordinates are particularly suitable for physics-based modeling because the Euler-Lagrange equations naturally operate in arbitrary coordinate systems. Unlike Cartesian joint positions, generalized coordinates can be chosen to respect natural constraints (e.g., constant bone lengths are automatically satisfied when using joint angles).

### 2.1.4 Alternative Representations

Other representations have been explored in specific contexts:

- **Body part positions**: Instead of joints, some methods predict positions of semantic body parts (head, torso, hands, feet). This provides a coarser but more robust representation.

- **Implicit representations**: Neural fields that implicitly represent body occupancy or signed distance functions have been used for reconstruction but are less common for prediction due to computational cost.

- **Fourier and wavelet bases**: Periodic motions (walking, running) can be efficiently represented in frequency domains, though this is less suitable for aperiodic motions.

For this thesis, we primarily use the SMPL parameterization (q = {θ, T}) as it provides a good balance of expressiveness, physical interpretability, and compatibility with both data-driven and physics-based approaches.

## 2.2 Data-Driven Human Motion Prediction Methods

The past decade has witnessed rapid progress in data-driven approaches to human motion prediction, driven by the availability of large motion capture datasets and advances in deep learning architectures.

### 2.2.1 Early Statistical Methods

Before deep learning, statistical methods dominated human motion prediction research:

**Gaussian Process Dynamical Models (GPDM)** [Wang et al., 2007; Urtasun et al., 2008]: GPs model motion as a continuous-time stochastic process, learning a mapping from a low-dimensional latent space to high-dimensional poses. GPs provide principled uncertainty quantification but scale poorly with dataset size and struggle with multimodal distributions.

**Restricted Boltzmann Machines (RBMs)** [Brand & Hertzmann, 2000; Taylor & Hinton, 2009]: RBMs learn binary latent representations of motion data through energy-based models. Variants like conditional RBMs can generate motion sequences, but they require careful tuning and make strong assumptions about data distributions.

**Hidden Markov Models and Dynamical Systems** [Lehrmann et al., 2014]: These approaches model motion as a Markov process with hidden states, enabling prediction by state inference and transition. However, the Markov assumption (future depends only on current state, not history) is often too restrictive for complex motions.

These early methods demonstrated the feasibility of learning motion patterns from data but were limited in their capacity to capture complex, high-dimensional motion dynamics.

### 2.2.2 Recurrent Neural Networks

The advent of deep learning brought RNN-based approaches that could learn complex temporal dependencies:

**Sequence-to-Sequence RNNs** [Fragkiadaki et al., 2015; Martinez et al., 2017]: These encoder-decoder architectures use Long Short-Term Memory (LSTM) or Gated Recurrent Units (GRUs) to encode motion history into a hidden state, then decode future motion autoregressively. Martinez et al. (2017) demonstrated strong results on Human3.6M by training separate models for different actions.

**Action-Agnostic Models** [Chiu et al., 2019]: Instead of training action-specific models, these approaches learn a single model for all motion types by conditioning on action labels or learning action-invariant representations.

**Residual Connections** [Gopalakrishnan et al., 2019]: Adding residual connections from input to output helps RNNs maintain long-term dependencies and reduces training difficulty.

While RNN-based methods were effective for short-term prediction, they suffer from error accumulation in autoregressive generation and struggle to capture long-term dependencies. Additionally, they treat human body as a flat sequence of joints without leveraging skeletal structure.

### 2.2.3 Convolutional Neural Networks

CNNs have been adapted to motion prediction by treating sequences as 1D or 2D signals:

**Temporal CNNs** [Li et al., 2018; Büttepage et al., 2017]: 1D convolutions over time can efficiently capture local temporal patterns. Dilated convolutions expand receptive fields without increasing parameters. CNNs can be faster than RNNs and naturally parallel, but struggle with very long-term dependencies.

**Spatio-Temporal CNNs**: Some approaches use 2D convolutions over (space, time) grids where spatial dimensions correspond to body joints and temporal dimension to time steps. This allows simultaneous modeling of spatial and temporal relationships.

CNN-based methods often require fixed-length input/output windows and can struggle with variable-length sequences, limiting their flexibility.

### 2.2.4 Graph Convolutional Networks

Recognizing that the human skeleton has inherent graph structure, many recent methods employ Graph Convolutional Networks:

**Structured Prediction** [Aksan et al., 2019]: GCNs operate on skeletal graphs where nodes represent joints and edges represent bones. Graph convolutions aggregate information from neighboring joints, respecting skeletal topology.

**Spatio-Temporal Graph CNNs** [Mao et al., 2019; Sofianos et al., 2021]: These extend GCNs with temporal edges, creating spatio-temporal graphs. Graph convolutions alternate between spatial (along bones) and temporal (across time) dimensions.

**Multi-Scale Residual GCN (MSR-GCN)** [Dang et al., 2021]: MSR-GCN uses multi-scale spatial graphs (full body, kinematic chains, individual joints) to capture dependencies at different granularities.

**Skeleton-Parted Graph Scattering (SPGSN)** [Li et al., 2022]: SPGSN partitions the skeleton into semantic parts and applies graph scattering transforms for more robust feature extraction.

GCN-based methods effectively leverage skeletal structure but still primarily learn from data patterns without explicit physics reasoning.

### 2.2.5 Transformer-Based Methods

Transformers have recently been applied to motion prediction, leveraging self-attention to capture long-range dependencies:

**Spatio-Temporal Transformers** [Aksan et al., 2021]: Self-attention over both spatial (joints) and temporal (frames) dimensions enables modeling of complex dependencies without inductive biases of CNNs or GCNs.

**Pose Transformers (POTR)** [Martínez-González et al., 2021]: Non-autoregressive transformers predict all future frames in parallel, avoiding error accumulation but potentially losing temporal coherence.

**PoseGPT** [Lucas et al., 2022]: Quantization-based transformers treat motion as discrete tokens, enabling powerful sequence modeling from large language model architectures.

**History Repeats Itself (HisRep)** [Mao et al., 2020]: Attention mechanisms retrieve similar historical motion patterns from training data to guide prediction.

Transformer-based methods achieve state-of-the-art results on many benchmarks but have high computational costs and can be difficult to interpret.

### 2.2.6 MLP-Based Methods

Surprisingly, recent work shows that simple MLPs can be highly effective:

**siMLPe** [Guo et al., 2023]: This method uses pure MLP architectures with spatial and temporal mixing layers. Despite simplicity, siMLPe achieves competitive or superior results compared to complex GCN and transformer methods, suggesting that architecture complexity is not always necessary.

**EqMotion** [Xu et al., 2023]: This approach enhances MLPs by incorporating geometric equivariance—the property that predictions should transform appropriately under 3D rotations and translations. Equivariant networks learn more efficiently from limited data.

The success of MLP-based methods suggests that with sufficient data and appropriate inductive biases (equivariance, proper normalization), simpler architectures can match or exceed complex alternatives.

### 2.2.7 Generative Models

To address the multimodal nature of motion prediction, generative models have been explored:

**Generative Adversarial Networks** [Gui et al., 2018; Barsoum et al., 2018; Kundu et al., 2019]: GANs learn to generate diverse motion samples by training a generator to fool a discriminator. This can produce multiple plausible futures but training can be unstable.

**Variational Autoencoders** [Yuan & Kitani, 2019, 2020]: VAEs learn probabilistic latent representations, enabling sampling of diverse predictions with principled uncertainty quantification. DLow [Yuan & Kitani, 2020] introduces a learnable prior to improve sample diversity.

**Diffusion Models** [Salzmann et al., 2022; Yuan et al., 2023]: Diffusion models gradually denoise random samples into predictions, enabling high-quality diverse samples. However, they require many denoising steps, increasing computational cost.

**Normalizing Flows**: These models learn invertible transformations from simple distributions to complex motion distributions, enabling both sampling and exact likelihood computation.

While generative models can produce diverse predictions, they often sacrifice accuracy for diversity. Many applications require the most likely prediction rather than a distribution over possibilities.

### 2.2.8 Limitations of Purely Data-Driven Methods

Despite impressive progress, purely data-driven approaches suffer from fundamental limitations:

1. **Physics Violations**: Without explicit constraints, predictions can violate conservation laws, exhibit foot skating, penetrate the ground, or show unrealistic accelerations.

2. **Poor Generalization**: Models may memorize training data patterns and fail on out-of-distribution inputs (unusual poses, unseen environments, novel motion styles).

3. **Error Accumulation**: Autoregressive prediction compounds errors over time as each prediction becomes input for the next.

4. **Lack of Interpretability**: Deep models are black boxes—when predictions fail, it's unclear whether the failure stems from insufficient capacity, inadequate training data, or fundamental modeling limitations.

5. **Data Efficiency**: Learning complex motion dynamics from scratch requires massive datasets, yet motion capture data remains limited compared to other domains (e.g., language, images).

These limitations motivate the incorporation of physics principles, which provide universal constraints that hold regardless of motion style, context, or environment.

## 2.3 Physics-Based Human Dynamics Modeling

Physics-based approaches to human motion modeling have a long history in computer graphics, robotics, and biomechanics. This section reviews the foundations of rigid body dynamics and their application to human motion.

### 2.3.1 Euler-Lagrange Equations

The Euler-Lagrange equations provide a powerful framework for describing the motion of mechanical systems. For a system with generalized coordinates q, the equations take the form:

d/dt(∂L/∂q̇) - ∂L/∂q = Q

where L = T - V is the Lagrangian (kinetic energy T minus potential energy V), and Q represents generalized forces (external forces, joint torques, etc.).

For multibody systems like the human body, these equations can be rewritten as:

M(q)q̈ + C(q,q̇) = G(q)

where:
- M(q) ∈ ℝ^(n×n) is the generalized inertia matrix (mass matrix)
- C(q,q̇) ∈ ℝ^n represents Coriolis, centrifugal, and gravitational forces
- G(q) ∈ ℝ^n represents generalized forces (torques, external forces)
- n is the number of degrees of freedom

**Forward Dynamics**: Given current state (q, q̇) and forces G, solve for acceleration:
q̈ = M(q)^(-1)[G - C(q,q̇)]

Then integrate to obtain next state:
q̇(t+Δt) = q̇(t) + q̈(t)Δt
q(t+Δt) = q(t) + q̇(t)Δt

**Inverse Dynamics**: Given a motion trajectory (q(t), q̇(t), q̈(t)), compute the forces that produced it:
G = M(q)q̈ + C(q,q̇)

The forward-inverse duality is fundamental: forward dynamics predicts motion from forces, inverse dynamics infers forces from motion.

### 2.3.2 Rigid Body Dynamics Algorithms

Efficient algorithms exist for computing the terms in the Euler-Lagrange equations:

**Recursive Newton-Euler Algorithm (RNEA)** [Featherstone, 2014]: Computes inverse dynamics in O(n) time through two passes: forward pass computes link velocities and accelerations, backward pass computes forces.

**Articulated Body Algorithm (ABA)** [Featherstone, 2014]: Computes forward dynamics in O(n) time, more efficient than explicitly inverting the mass matrix M.

**Composite Rigid Body Algorithm (CRBA)**: Efficiently computes the mass matrix M in O(n²) time.

These algorithms exploit the tree structure of articulated bodies (the human skeleton is a kinematic tree) to achieve computational efficiency. For human motion with ~25 joints, these computations are very fast (microseconds on modern hardware).

### 2.3.3 Applications in Human Motion Analysis

Physics-based dynamics have been extensively used in human motion analysis:

**Motion Reconstruction from Video**: Several methods use physics-based models to improve monocular 3D pose estimation. Given noisy pose estimates from vision, they formulate optimization problems that jointly estimate pose and physical parameters while enforcing dynamics constraints [Li et al., 2019; Shimada et al., 2020, 2021; Gärtner et al., 2022; Huang et al., 2022].

These approaches typically alternate between:
1. Fitting SMPL parameters to image observations
2. Solving inverse dynamics to estimate forces
3. Simulating forward dynamics to enforce physical plausibility
4. Adjusting parameters to minimize discrepancy with observations

**Physics-Based Motion Synthesis**: In graphics, physics-based character control generates realistic animation by simulating forward dynamics under learned control policies [Yuan et al., 2021]. Reinforcement learning trains policies that produce natural motion while achieving task objectives (e.g., reaching targets, maintaining balance).

**Biomechanics Analysis**: In biomechanics, inverse dynamics analysis computes joint torques, ground reaction forces, and muscle activations from measured motion and force plate data. This enables assessment of movement efficiency, injury risk, and rehabilitation progress.

### 2.3.4 Limitations of Pure Physics-Based Approaches

While physics-based models are grounded in first principles, they face challenges in practice:

1. **Unknown Parameters**: Many physical parameters are unknown—body mass distribution, muscle force limits, joint stiffness and damping, friction coefficients. Estimating these from observations is difficult.

2. **Model Complexity**: Realistic biomechanics require complex models (muscles, tendons, compliant contacts) that are computationally expensive and have many parameters.

3. **Contact Discontinuities**: Contact creates discontinuous dynamics (sudden velocity changes, stick-slip transitions) that are numerically challenging and sensitive to parameters.

4. **Inverse Problem Ill-Posedness**: Inverse dynamics has no unique solution—many force configurations can produce the same motion (motor redundancy).

5. **Need for Initialization**: Forward simulation requires initial conditions and control inputs. In prediction tasks, we don't know what controls a person will use.

These limitations motivate hybrid approaches that combine physics constraints with data-driven learning.

## 2.4 Physics-Informed Neural Networks

Physics-informed neural networks represent an emerging paradigm that integrates physical laws into machine learning models. While initially developed for solving partial differential equations, the concepts have broad applicability.

### 2.4.1 Foundations of Physics-Informed Learning

**Physics-Informed Neural Networks (PINNs)** [Raissi et al., 2019]: PINNs solve differential equations by training neural networks to minimize residuals of the governing equations. For a PDE F(u, ∂u/∂t, ∂²u/∂x², ...) = 0, a network approximates u(x,t) and is trained to minimize:

L = ||u_NN(x_b, t_b) - u_b||² + λ||F(u_NN, ∂u_NN/∂t, ...)||²

where the first term enforces boundary/initial conditions and the second enforces the PDE.

Automatic differentiation enables computing derivatives of neural network outputs with respect to inputs, making it straightforward to evaluate PDE residuals.

**Lagrangian Neural Networks** [Cranmer et al., 2020]: These learn Lagrangian functions L(q, q̇) from trajectory data, then use the learned Lagrangian to predict future motion via the Euler-Lagrange equations. This ensures predictions respect fundamental physics structure.

**Hamiltonian Neural Networks**: Similar to Lagrangian networks but learn Hamiltonian H(q, p) where p is momentum. Hamiltonian mechanics provides an alternative but equivalent formulation of classical mechanics with nice conservation properties.

### 2.4.2 Applications Beyond PDEs

Physics-informed learning has been applied in various domains:

**Fluid Dynamics**: Learning flow fields that satisfy Navier-Stokes equations from sparse measurements.

**Structural Mechanics**: Predicting stress and strain in materials under loading conditions.

**Climate Modeling**: Learning atmospheric dynamics that conserve mass and energy.

**Molecular Dynamics**: Simulating molecular systems with learned interatomic potentials that respect physical symmetries.

The key insight is that incorporating known physics as constraints or inductive biases improves generalization, data efficiency, and interpretability.

### 2.4.3 Physics-Informed Human Motion Modeling

Recent work has begun applying physics-informed learning to human motion:

**PIMNet** [Zhang et al., 2022]: Uses neural networks to learn physical parameters (mass matrix M, bias forces C, external forces G) from motion history, then solves Euler-Lagrange equations to predict future motion. This approach shows improved accuracy over pure data-driven methods but doesn't distinguish between different scales of physics.

**PhysMoP** [Zhang et al., 2024]: The foundation for our work. PhysMoP explicitly characterizes forward and inverse dynamics through neural networks:

- **Inverse Dynamics**: MLPs estimate M, C, G from motion history
- **Forward Dynamics**: ODE solver computes next state from M, C, G
- **Data-Driven Model**: MLP directly predicts motion for long-term dependencies
- **Fusion Model**: Learns to combine physics and data-driven predictions

PhysMoP demonstrated substantial improvements over state-of-the-art methods, especially for short-term prediction (80-400ms), with up to 10x error reduction at 80ms horizon. However, it treats all physics at a single scale without hierarchical decomposition or explicit contact handling.

**MotionAug** [Maeda & Ukita, 2022]: Uses physics-based simulation to augment training data by correcting artifacts in synthetic motion sequences, improving downstream prediction models.

These works validate the value of physics-informed approaches but leave room for further innovation in how physics is structured and combined with learning.

## 2.5 Hierarchical Representation Learning

Hierarchical organization is ubiquitous in complex systems, including biological motor control. This section reviews hierarchical representations in machine learning and their application to motion modeling.

### 2.5.1 Hierarchical Motor Control in Neuroscience

Neuroscience research reveals that biological motor control is hierarchically organized:

**High-Level Planning (Cortical)**: Prefrontal and premotor cortices plan movement goals and strategies at an abstract level—where to reach, which direction to walk.

**Mid-Level Coordination (Cerebellar)**: Cerebellum coordinates limb movements and maintains timing, translating abstract goals into coordinated muscle synergies.

**Low-Level Execution (Spinal)**: Spinal circuits generate detailed muscle activation patterns through reflexes and central pattern generators.

This hierarchy reduces computational burden (high levels don't micromanage details) and provides robustness (low levels handle local perturbations without high-level intervention).

### 2.5.2 Hierarchical Variational Autoencoders

Hierarchical VAEs learn multi-level latent representations:

**Ladder VAEs**: Stack multiple latent layers where each level captures different abstractions. Top levels capture global structure, bottom levels capture local details.

**Hierarchical Prior Models**: Learn conditional priors p(z_l|z_{l+1}) where higher-level latents condition lower levels, creating top-down generative models.

Benefits include:
- Better sample quality (hierarchical generation is more stable)
- More interpretable latents (each level has semantic meaning)
- Improved generalization (higher levels capture transferable abstractions)

### 2.5.3 Hierarchical Action Representations

In robotics and RL, hierarchical action spaces simplify complex control:

**Hierarchical Reinforcement Learning**: Learn policies at multiple temporal abstractions—options (mid-level skills) composed into policies (high-level plans).

**Skills and Primitives**: Decompose complex behaviors into reusable skills (grasping, locomotion gaits) that can be sequenced by high-level planners.

**Hierarchical Imitation Learning**: Learn from demonstrations at multiple levels—task-level plans, trajectory-level motions, low-level controls.

### 2.5.4 Multi-Scale Spatial Representations

Vision models often use hierarchical spatial decompositions:

**Feature Pyramids**: CNNs naturally create feature hierarchies—early layers capture edges and textures, deeper layers capture objects and scenes.

**Part-Based Models**: Represent objects as hierarchies of parts—human is composed of torso and limbs, limbs composed of segments, segments composed of joints.

**Graph Coarsening**: Hierarchical graph pooling creates multi-scale graph representations where coarse graphs capture global structure and fine graphs capture local details.

### 2.5.5 Application to Motion Modeling

Several works have explored hierarchical representations for motion:

**Hierarchical Graph CNNs**: Multi-scale skeletal graphs at different levels (full body, limb chains, individual joints) enable capturing dependencies at multiple granularities [Dang et al., 2021].

**Hierarchical Action Recognition**: Recognize actions at multiple semantic levels (e.g., "eating" contains "reaching", "grasping", "bringing to mouth").

**Coarse-to-Fine Generation**: Generate motion in multiple passes—first generate coarse trajectory, then refine with details.

However, these works use hierarchy primarily for representation learning without explicit physics at multiple scales.

## 2.6 Contact and Interaction Modeling

Contacts between the human body and environment profoundly affect motion dynamics. This section reviews contact modeling approaches.

### 2.6.1 Contact Mechanics Fundamentals

Contact creates constrained motion governed by:

**Signorini Conditions**: For contact point with normal gap distance d and normal force f_n:
- d ≥ 0 (no penetration)
- f_n ≥ 0 (repulsive force only)
- d · f_n = 0 (complementarity: either in contact with force, or separated with no force)

**Friction Constraints**: Tangential friction forces f_t must satisfy:
- ||f_t|| ≤ μf_n (Coulomb friction)
- Stick condition: v_t = 0 and ||f_t|| < μf_n
- Slip condition: v_t ≠ 0 and ||f_t|| = μf_n

**Impact Equations**: Sudden velocity changes during impact satisfy:
- v^+ - v^- = -(1+e)v_{normal}^- (Newton's restitution law)
where e ∈ [0,1] is coefficient of restitution.

### 2.6.2 Contact Detection

Identifying when and where contact occurs is non-trivial:

**Geometric Contact Detection**: Compute distances between body vertices and environment geometry. Contact declared when distance < threshold. Advantages: simple, fast. Disadvantages: requires environment geometry, sensitive to thresholds.

**Learning-Based Contact Detection** [Rempe et al., 2020]: Train classifiers to predict contact probabilities from motion features (velocities, positions, past contacts). Advantages: handles partial observations, robust to noise. Disadvantages: requires labeled training data.

**Hybrid Approaches**: Combine geometric cues (height above ground) with learned priors (typical contact patterns for different motions).

### 2.6.3 Contact-Constrained Dynamics

Simulating motion with contacts requires specialized algorithms:

**Complementarity Formulation**: Contacts are modeled as complementarity constraints:

M(q)q̈ + C(q,q̇) = G + J^T f_c
subject to: d(q) ≥ 0, f_c ≥ 0, d(q)^T f_c = 0

where J is the contact Jacobian and f_c are contact forces.

This leads to Linear Complementarity Problems (LCPs) or Nonlinear Complementarity Problems (NCPs) that can be solved by specialized algorithms.

**Penalty Methods**: Approximate hard contact constraints with stiff spring-damper forces:
f_c = -k·max(0, -d) - b·v_contact

Advantages: simple, stable for stiff contacts. Disadvantages: requires tuning stiffness k, may allow small penetrations.

**Impulse-Based Methods**: Detect collisions, then apply impulses to prevent interpenetration. Fast and effective for rigid bodies but can have energy artifacts.

### 2.6.4 Contact in Motion Prediction

Few motion prediction methods explicitly model contacts:

**Contact-Aware Pose Estimation**: Some reconstruction methods detect foot contacts and enforce zero velocity constraints [Shimada et al., 2020; Gärtner et al., 2022].

**Physics-Based Reconstruction**: Joint estimation of motion and contact forces from video by solving contact-constrained inverse dynamics [Rempe et al., 2020; Li et al., 2019].

**Scene-Aware Prediction**: Predict motion while avoiding collisions with scene geometry [Luo et al., 2022; Huang et al., 2022].

However, to our knowledge, no prior work on motion prediction explicitly integrates contact detection, contact-constrained forward dynamics, and contact-aware fusion in a unified framework.

### 2.6.5 Foot Skating Problem

Foot skating—unrealistic sliding of feet during ground contact—is a pervasive artifact in motion prediction and generation:

**Causes**:
1. Data-driven models don't enforce contact constraints
2. Small prediction errors in foot position accumulate
3. Models don't distinguish contact vs. flight phases

**Existing Solutions**:
1. Post-processing: Detect contacts and project feet to ground [inverse kinematics]
2. Constraints during training: Penalize foot velocity during detected contacts
3. Physics-based refinement: Re-simulate with contact constraints

These approaches treat foot skating as a post-hoc correction rather than fundamentally addressing contact awareness in the prediction model itself.

## 2.7 Research Gaps and Thesis Motivation

Based on the comprehensive review above, we identify several critical gaps in existing literature that motivate our contributions:

### Gap 1: Single-Level Physics Constraints

**Existing Limitation**: Current physics-informed methods (PhysMoP, PIMNet) treat physics as monolithic constraints applied uniformly at a single scale. However, human motion inherently involves multiple levels of organization:
- Global level: balance, momentum, energy
- Limb level: coordination, kinematics
- Joint level: detailed pose, smoothness

**Our Contribution**: We propose the first hierarchical physics-informed framework that explicitly models physics at three scales, with causal information flow from coarse to fine. This mirrors biological motor control and provides better long-term stability and interpretability.

### Gap 2: Implicit Contact Handling

**Existing Limitation**: Most methods either ignore contacts entirely or handle them implicitly through learned patterns. Even physics-informed methods don't explicitly model contact constraints in their dynamics equations.

**Our Contribution**: We introduce explicit contact detection, contact-constrained forward dynamics, and contact-aware fusion. This prevents common artifacts (foot skating, penetration) and improves physical consistency.

### Gap 3: Lack of Multi-Scale Physics Evaluation

**Existing Limitation**: Evaluation focuses primarily on joint position error (MPJPE). Physical plausibility is rarely quantified beyond acceleration error. There's no systematic way to identify whether prediction failures stem from global trajectory errors, limb coordination problems, or joint-level noise.

**Our Contribution**: We introduce novel metrics (Physics Consistency Score, Hierarchical Error Decomposition, Foot Skating Error) that quantify physical plausibility at multiple scales and provide interpretable diagnostics.

### Gap 4: Fixed Fusion Strategies

**Existing Limitation**: Methods that combine multiple predictors (data-driven + physics-based) typically use learned scalar weights or fixed time-dependent schedules. These don't adapt to motion characteristics or confidence indicators.

**Our Contribution**: We propose physics-guided adaptive fusion where weights depend on physics validity scores (conservation law violations) and contact confidence. This automatically adjusts trust in different models based on their reliability for each frame.

### Gap 5: Limited Interpretability

**Existing Limitation**: Deep learning models are black boxes. When predictions fail, it's difficult to diagnose whether the problem is global trajectory planning, limb coordination, joint-level details, contact timing, or something else.

**Our Contribution**: Our hierarchical decomposition provides interpretable insights—we can visualize contributions from each level, show attention weights between levels, and decompose errors hierarchically. This aids both research (understanding failure modes) and applications (safety-critical systems need interpretable predictions).

### Gap 6: Insufficient Evaluation of Physical Consistency

**Existing Limitation**: Most benchmarks emphasize position accuracy over physical plausibility. Models can achieve good MPJPE while violating physics (momentum drift, energy gain, foot skating).

**Our Contribution**: We establish comprehensive evaluation protocols that measure both accuracy and physical consistency, enabling fair comparison of physics-informed methods.

---

## Summary

This chapter has provided a comprehensive review of research relevant to physics-informed human motion prediction. We covered:

1. **Representations**: From joint positions to parametric body models (SMPL) and generalized coordinates suitable for physics-based modeling.

2. **Data-Driven Methods**: Evolution from statistical approaches through RNNs, CNNs, GCNs, to transformers and modern MLP-based methods, culminating in state-of-the-art approaches like siMLPe and EqMotion.

3. **Physics-Based Dynamics**: Euler-Lagrange equations, forward/inverse dynamics, and their applications in motion analysis and synthesis.

4. **Physics-Informed Learning**: Integration of physics constraints into neural networks, particularly the pioneering PhysMoP framework.

5. **Hierarchical Representations**: Biological motivation and machine learning approaches to hierarchical modeling.

6. **Contact Modeling**: Contact mechanics fundamentals, detection methods, constrained dynamics, and the persistent challenge of foot skating.

7. **Research Gaps**: Critical limitations of existing work that motivate our contributions in hierarchical physics-informed prediction and explicit contact awareness.

The following chapters will detail our technical approach to addressing these gaps and present experimental validation of our methods.

---

## References

This background chapter synthesizes information from the 72 references cited in Zhang et al. (2024) and additional relevant works. Key foundational papers include:

**Physics-Based Dynamics:**
- Featherstone, R. (2014). Rigid Body Dynamics Algorithms. Springer.

**Early Statistical Methods:**
- Wang, J. M., Fleet, D. J., & Hertzmann, A. (2007). Gaussian process dynamical models for human motion. TPAMI.
- Brand, M., & Hertzmann, A. (2000). Style machines. SIGGRAPH.

**Deep Learning for Motion:**
- Martinez, J., Black, M. J., & Romero, J. (2017). On human motion prediction using RNNs. CVPR.
- Mao, W., Liu, M., & Salzmann, M. (2020). History repeats itself: Human motion prediction via motion attention. ECCV.
- Guo, W., Du, Y., Shen, X., Lepetit, V., Alameda-Pineda, X., & Moreno-Noguer, F. (2023). Back to MLP: A simple baseline for human motion prediction. WACV.

**Physics-Informed Approaches:**
- Zhang, Y., Kephart, J. O., & Ji, Q. (2024). Incorporating physics principles for precise human motion prediction. WACV.
- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks. Journal of Computational Physics.
- Cranmer, M., et al. (2020). Lagrangian neural networks. arXiv.

**Contact and Reconstruction:**
- Rempe, D., et al. (2020). Contact and human dynamics from monocular video. ECCV.
- Shimada, S., et al. (2021). Neural monocular 3D human motion capture with physical awareness. TOG.

A complete bibliography will be provided in the final thesis document.

---

**End of Introduction and Background Chapter**

*This document provides the foundation for understanding the motivation, context, and technical background of this thesis. The following chapters will present our novel contributions in detail.*
