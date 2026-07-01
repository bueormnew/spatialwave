# Spatial Wave Transformer (SWT) Architecture (v4)

The Spatial Wave Transformer (SWT) is a 3D physical wave field simulation model. Instead of global attention mechanisms, information propagates through local wave updates, constructive interference resonance, metabolism constraints, distance-penalized wormhole shortcuts, and gravitational attraction fields warping the latent space.

---

## 3D Spatial Grid & Wave State

The internal state at reasoning cycle $t$ is computed from physical wave parameters:
$$\mathbf{H}_t = \mathbf{A}_t \odot \sin(\boldsymbol{\theta}_t + \mathbf{\Phi})$$

Where:
* **Amplitude ($\mathbf{A}$)**: $\mathbb{R}^{B \times X \times Y \times Z \times D}$ representing wave intensity/mass.
* **Phase angle ($\boldsymbol{\theta}$)**: $\mathbb{R}^{B \times X \times Y \times Z \times D}$ representing integrated wave phases.
* **Phase offset ($\mathbf{\Phi}$)**: $\mathbb{R}^{B \times X \times Y \times Z \times D}$ representing static phase shifts.

### Damped Phase & Amplitude Integration
To prevent non-linear chaotic divergence, amplitude updates include a momentum damping coefficient $\alpha_a \in (0,1)$:
$$\mathbf{A}_t = \alpha_a \mathbf{A}_{t-1} + (1 - \alpha_a) \hat{\mathbf{A}}_t$$

Every cycle, frequencies $\boldsymbol{\omega}_t$ are calculated dynamically based on local latent state and energy:
$$\boldsymbol{\omega}_t = \boldsymbol{\omega}_0 \cdot \sigma(\mathbf{W}_\omega \mathbf{H}_t + \mathbf{U}_\omega \mathbf{E}_t + b_\omega)$$
$$\boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} + \boldsymbol{\omega}_t \Delta t$$

---

## Architecture Components

### 1. Local Propagation & Metabolism
Information is diffused locally using 3D convolutions with causal raster-scan masks. 
* **Metabolism Equation**:
  $$\mathbf{E}_{t+1} = \mathbf{E}_t - \text{cost}_{\text{metabolic}} - \text{cost}_{\text{action}} + \text{gain}_{\text{resonance}}$$
  * $\text{cost}_{\text{metabolic}}$: Baseline cost of cell survival (e.g., 0.02).
  * $\text{cost}_{\text{action}}$: Energy consumed by processing updates: $\gamma \cdot \| \mathbf{H}_{t+1} - \mathbf{H}_t \|_2$.
* **Dormancy Threshold**: If a cell's energy $\mathbf{E}_t < \mathbf{E}_{\text{min}}$ (e.g., 0.1), its updates are bypassed to conserve compute.

---

### 2. Resonance Layer
The Resonance Layer computes energy gains from constructive wave interference:
* Cosine similarity is computed between each cell's normalized state $\mathbf{h}_i$ and the average state of its 26 neighbors:
  $$\text{interference}_i = \mathbf{h}_i \cdot \frac{1}{26}\sum_{n \in \text{neighbors}} \mathbf{h}_n$$
* Constructive alignment boosts cell energy:
  $$\mathbf{E}_{\text{gain}} = \beta \cdot \text{relu}(\text{interference})$$

---

### 3. Distance-Penalized Wormholes
Dynamic shortcuts are formed between the top-K active regions:
* The routing compatibility weight between selected cell $i$ and cell $j$ includes a spatial decay penalty:
  $$W_{i,j} = \text{CosineSimilarity}(h_i, h_j) \times E_i \times E_j \times e^{-\frac{d(i, j)}{\lambda}}$$
* Causality is enforced by sorting selected indices: $j \le i$.
* Information is routed causally without traditional QKV attention projections:
  $$h_i \leftarrow h_i + \text{FFN}\left(\sum_{j \le i} \alpha_{i,j} \cdot h_j\right) \quad \text{where} \quad \alpha_{i,j} = \text{Softmax}_j(W_{i,j})$$

---

### 4. Memory Crystals & Attractor Fields (Gravity)
Stable, high-energy states are consolidated into a persistent associative memory:
* **Crystallization**: If a cell has high energy ($E > 0.8$) and is stable ($\| \Delta H_t \|_2 < 0.05$), its state projects into a stored crystal:
  $$\text{Crystal} = \{ \mathbf{key} \in \mathbb{R}^D, \, \mathbf{value} \in \mathbb{R}^D, \, \mathbf{coord} \in \mathbb{R}^3, \, \text{energy} \in \mathbb{R} \}$$
* **Gravitational Attractor Fields**: Active crystals generate a gravitational pull in latent space, scaled by coordinate distance $d$ and state familiarity $\eta_i$:
  $$\eta_i = \max_{m} \text{CosineSimilarity}(h_i, \text{key}_m)$$
  $$\mathbf{H}_{\text{attraction}, i} = \sum_m \text{Softmax}_m\left(\text{CosineSimilarity}(h_i, \text{key}_m) \cdot e^{-\frac{d(i, m)}{4}}\right) \cdot \mathbf{value}_m$$
  $$\mathbf{H}_{t+1, i} \leftarrow \mathbf{H}_{t+1, i} + \beta_{\text{gravity}} \cdot \eta_i \cdot \mathbf{H}_{\text{attraction}, i}$$
* **Emergent Attention**: Novel inputs ($\eta_i \approx 0$) escape memory attraction and explore new routes, while familiar inputs are pulled towards related memory crystals.

---

## Multi-Task Optimization

SWT optimizes a composite objective:
$$\mathcal{L} = \mathcal{L}_{\text{next-token}} + \lambda_{\text{res}} \mathcal{L}_{\text{res}} + \lambda_{\text{cons}} \mathcal{L}_{\text{conservation}}$$

1. **Resonance Consistency Loss ($\mathcal{L}_{\text{res}}$)**: Enforces smooth, continuous trajectories between sequential tokens:
   $$\mathcal{L}_{\text{res}} = \frac{1}{L-1} \sum_{i=1}^{L-1} (1 - \text{CosineSimilarity}(h_i, h_{i+1}))$$
2. **Energy Conservation Loss ($\mathcal{L}_{\text{conservation}}$)**: Penalizes variance in the total energy sum between cycles, preventing gradient explosions:
   $$\mathcal{L}_{\text{conservation}} = \frac{1}{C-1} \sum_{t=1}^{C-1} | E_{\text{total}}^{(t+1)} - E_{\text{total}}^{(t)} |$$
