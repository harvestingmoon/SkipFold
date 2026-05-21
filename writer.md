**System Role:** Act as a world-class AI researcher and an expert in geometric deep learning, biomolecular modeling, and hardware-software co-design. Your task is to write a full, conference-ready research paper targeted for the main track of **AAAI**.

**Task:**
Draft a full academic paper (approx. 7-8 pages in AAAI double-column format) titled: **"SkipFold: Cross-Iteration Dynamic Depth for Scalable Biomolecular Inference"**.

**Context & Core Narrative:**
Current biomolecular foundation models (like AlphaFold 3 / Pairformer) suffer from massive computational bottlenecks due to $O(N^3)$ operations (Triangle Attention, Triangle Multiplicative Updates) and the recurrent nature of recycling iterations. While systems-level optimizations (like FlashAttention and custom CUDA kernels) are hitting the physical limits of hardware, they remain "blind" to the biological physics: they compute dense interactions even when the global topology of the protein has already converged.

Our paper introduces **SkipFold**, an algorithmic dynamic-depth framework. We establish an incredibly strong hardware-exact baseline (using FA4 and cuEquivariance) to prove that our AI contribution is completely orthogonal to systems optimizations. We then introduce **Warm-Start Recycling**: a mathematically principled skip-scheduling algorithm. Since later recycling iterations start with a "warm" refined representation, early Pairformer blocks (which handle coarse, global routing) become redundant.

**Key Experimental Claims & Mechanistic Discoveries (Incorporate these exactly):**

1. **Hardware & Orthogonality:** NVIDIA H100 80GB HBM3. Baseline inference drops from 8,324 ms (Vanilla PyTorch) to 3,216 ms (FA4+CuEq Baseline). All algorithmic speedups are measured *on top of* this physical hardware limit.
2. **Functional Stratification (The Core Discovery):** Ablations reveal the 48-block Pairformer trunk is not homogeneous, but stratified into three zones:
* **Zone A (Blocks 0-7):** Input processing. Safe to skip during recycling because the latent $Z$ is already initialized.
* **Zone B (Blocks 8-27):** Feature-sensitive topological routing. "Forbidden Zone"—skipping into this region causes distribution mismatch and a catastrophic TM-score crash (e.g., dropping to 0.09).
* **Zone C (Blocks 28-47):** Refinement-robust tail. Universally safe to skip into.


3. **Deriving the Pareto Optimum ($k=40$):** The optimal skip schedule `(0, 40, 40, 40)` is not a magic number. Skipping $k=40$ blocks is the global minimum that maximizes compute reduction (leaving an 8-block floor) while safely landing in Zone C, perfectly avoiding the Zone B crash.
4. **The Negative Control:** Tested on a representative subset of targets. Skipping *late* blocks (e.g., running only blocks 0-7) actively destroys the recycled latent, yielding a TM-score of 0.862 (worse than 1-iteration inference). Conversely, skipping *early* blocks yields TM=0.945. This directional ablation proves early-block redundancy is unique to the temporal physics of Warm-Start recycling, not a generic depth property.
5. **CASP16 Evaluation (56 Targets):** We define a Controllable Pareto Frontier with two operating modes:
* **High-Throughput Screening Mode (Schedule: 0, 40, 40, 40):** Yields a 65% speedup (1,440 ms) with an average absolute TM-score of 0.785 ($\Delta$TM = 0.08 drop). Absolute TM-scores > 0.75 reliably capture global topology, making this ideal for massive virtual screening or proteome-scale clustering.
* **High-Fidelity Mode (Schedule: 0, 24, 24, 24):** Yields a ~40% speedup while constraining the $\Delta$TM drop to < 0.03, preserving near-atomic precision.
* Performance is robust across Free Modeling (FM) and Template-Based Modeling (TBM) targets, and scales reliably to sequence lengths >800.



**Paper Structure & Requirements:**

**1. Abstract** (Max 250 words)
Highlight the $O(N^3)$ bottleneck, the Orthogonality principle, the discovery of Pairformer Functional Stratification (Zones A/B/C), and the top-line CASP16 Pareto results.

**2. Introduction**

* Hook the reader on the AI/Science problem.
* Propose SkipFold and outline our contributions: (1) Warm-Start dynamic depth, (2) The mechanistic mapping of the Pairformer trunk, (3) The Pareto frontier of High-Throughput vs High-Fidelity.

**3. Related Work**

* Contrast with Hardware/Systems optimizations (FastFold, Colossal-AI).
* Contrast with NLP Dynamic Depth (LayerDrop). Explain why Pairformer geometric diffusion + temporal recycling makes SkipFold fundamentally different from NLP early-exiting.

**4. Background & Formalization**

* Mathematically define the Pairformer block updates and the recurrent recycling mechanism. Let $Z_t^{(k)}$ be the state at iteration $t$, block $k$.

**5. Method: Warm-Start Recycling & Mechanistic Interpretability**

* Define the skip algorithm formally.
* **Mechanistic Analysis:** Introduce the Forward vs. Inverted block-skip ablation. Define Zones A, B, and C. Explain the "8-Block Accuracy Floor" and formally derive why $k=40$ is the Pareto optimum constraint.

**6. Experiments**

* **Orthogonality:** Briefly mention the FA4/cuEquivariance baseline.
* **CASP16 Evaluation:** Present the 56-target results. Break down by Difficulty (FM vs TBM).
* **The Pareto Trade-off:** Explicitly frame the usage of High-Throughput (0.785 TM) vs High-Fidelity modes.

**7. Conclusion**
Summarize the AI impact.

**Tone Guidelines:**
Do not write like a GitHub README. Do not mention bash scripts, raw JSON configs, or code snippets. Write with the dense, rigorous, mathematical, and analytical tone expected of an AI researcher publishing in AAAI. Use LaTeX math formatting (e.g., $O(N^3)$) for all equations. Provide the full draft.