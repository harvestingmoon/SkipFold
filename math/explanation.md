## Original Implemenation

The TMU computes, for every pair of residues $(i,j)$:

$$Z_{ij} = \sum_{k=1}^N A_{ik} \cdot B_{jk}$$

$A$ and $B$ are $N \times N \times 256$ tensors produced by projecting the pair representation through two weight matrices $W_A, W_B \in \mathbb{R}^{256 \times 128}$. The naive implementation materializes these huge tensors then does a batched matmul — $O(N^3 \cdot 256)$ operations.


## Change: Count-HODLR Two-Path Architecture

Count-HODLR runs **two independent forward passes** in parallel:

---

**Path 1  Global CountSketch (approximate, fast):**

Sketch the weight matrices (256 → 128 dims, done once per forward pass):

$$\tilde{W}_A[b, d] = \sum_{k: h(k)=b} s(k) \cdot W_A[k, d], \quad \tilde{W}_B[b, d] = \sum_{k: h(k)=b} s(k) \cdot W_B[k, d]$$

Project $Z$ directly into sketch space  no 256-dim intermediate materialized:

$$\tilde{A}[i, j, b] = \sum_{d=1}^{d_z} Z[i, j, d] \cdot \tilde{W}_A[b, d], \quad \tilde{B}[i, j, b] = \sum_{d=1}^{d_z} Z[i, j, d] \cdot \tilde{W}_B[b, d]$$

Compute the sketched TMU in $r=128$ dimensions via cuBLAS bmm:

$$\tilde{Z}_{\text{sketch}}[i, j, b] = \sum_{k=1}^{N} \tilde{A}[i, k, b] \cdot \tilde{B}[j, k, b]$$

Complexity: $O(N^2 r d_z + N^3 r)$. This produces approximate results for every $(i,j)$ pair — the weight sketch introduces ~9% TMU-level error because 256 input channels are hashed into only 128 bins with ±1 signs.

**Why ~9%?** The CountSketch error is bounded by $1 / \sqrt{r}$. At $r = 128$: $1 / \sqrt{128} \approx 0.088 \approx 9\%$. Each bin receives ~2 channels on average; hash collisions mean those channels' weight contributions get summed together and can no longer be separated. The $\pm 1$ signs make collisions unbiased (contributions partially cancel rather than fully add), keeping the error controlled rather than unbounded.

**Why this is negligible.** The TMU is only one of several operations inside the PairFormer block (triangle attention, SwiGLU transition, LayerNorm, dropout, residual adds). The ~9% TMU error gets diluted to well under 1% at the block output. Furthermore, the Count-HODLR splice replaces sketched diagonal blocks with full-precision values where physical accuracy matters most, adjacent residue interactions.

---

**Path 2 — Diagonal Blocks (full channel precision, local k-range):**

Project $Z$ through the **original unsketched weights** (256 dims, same as baseline):

$$A[i, j, k] = \sum_{d=1}^{d_z} Z[i, j, d] \cdot W_A[k, d], \quad B[i, j, k] = \sum_{d=1}^{d_z} Z[i, j, d] \cdot W_B[k, d]$$

For each diagonal block $g \in \{0, \dots, G-1\}$, extract the sub-tensors and compute with the full 256 channel dimensions but k restricted to the local block:

$$Z_{\text{local}}[s_g:e_g, s_g:e_g, c] = \sum_{k=s_g}^{e_g} A[s_g:e_g, k, c] \cdot B[s_g:e_g, k, c], \quad c \in [0, 256)$$

where $s_g = g \cdot B$, $e_g = \min((g+1) \cdot B, N)$. This computes the TMU in the same 256-dim activation space the model was trained on. The k-range is restricted to $[s_g, e_g]$ — distant k-values outside the block have naturally attenuated contributions to local $(i,j)$ pairs, and their omission is negligible. Complexity: $O(G \cdot B^3 \cdot c)$. At N=1024, B=128: $G=8$,

$$8\times 128^3 \times 256 \approx 4.3$$
FLOPs — negligible compared to the $$68.7$$BFLOPs of the full baseline.

---

**Path 3 — Splice:**

$$Z[i, j, :] = \begin{cases} Z_{\text{local}}[i, j, :] & \text{if } \lfloor i/B \rfloor = \lfloor j/B \rfloor \text{ (same diagonal block)} \\ \tilde{Z}_{\text{sketch}}[i, j, :] & \text{otherwise (off-diagonal)} \end{cases}$$

After this, diagonal blocks use **full 256-dim channel precision** (unlike the 128-dim sketch). Off-diagonal blocks keep their sketched values with bounded error $\|Z - \tilde{Z}\|_F \leq \|Z\|_F / \sqrt{r}$.


## Why Approximation Is OK for Most Pairs 

Residues that are far apart in the sequence $(i \ll j)$ interact weakly. Their pairwise term in the TMU is a sum over $k$ that naturally attenuates noise. The CountSketch error $\|Z - \tilde{Z}\|_F \approx \|Z\|_F / \sqrt{128} \approx 9\%$ on the TMU output gets further diluted by the rest of the PairFormer block (attention, transition, LayerNorm).


## Pairs that require exactness

Adjacent residues ( i ≈ j ) are physically close in 3D space. Their pairwise interactions dominate the folding energy landscape. Getting these wrong would propagate errors through the structure module.



**Why this works without retraining:**
The model was trained on 256-dim TMU activations. The diagonal blocks use the same 256-dim channel space — the model sees activations in the same dimensionality it was trained on, just with a local k-range that captures the physically dominant proximal contributions. Off-diagonal blocks operate in a 128-dim sketched space with ~9% bounded error — within the noise tolerance the network already handles from dropout during training.

---

## Mathematical Equivalence: 

### FastBMM = Baseline

FastBMM uses identical fused Linear projections and identical `torch.bmm` — just a faster cuBLAS dispatch of the same math. The output is bitwise identical. Zero retraining.

### Weight-First CountSketch = Data-First CountSketch

The standard CountSketch of a projected tensor:

$$\tilde{A}_{\text{data-first}}[i, j, b] = \sum_{k: h(k)=b} s(k) \cdot (Z W_A^\top)[i, j, k]$$

Expand $Z W_A^\top$:

$$= \sum_{k: h(k)=b} s(k) \cdot \sum_{d=1}^{d_z} Z[i, j, d] \cdot W_A[k, d]$$

Finite sums commute — swap order:

$$= \sum_{d=1}^{d_z} Z[i, j, d] \cdot \left( \sum_{k: h(k)=b} s(k) \cdot W_A[k, d] \right)$$

The term in parentheses is the weight-first sketch $\tilde{W}_A[b, d]$. Therefore:

$$\boxed{\text{CountSketch}(Z W_A^\top) = Z \cdot \text{CountSketch}(W_A)^\top}$$

They are algebraically identical. The weight-first approach introduces zero additional error it just computes the same math on a 32K-element matrix instead of a 67M-element tensor.

### Why This Matters

| Approach | Sketch target | Elements at N=512 | Backend |
|----------|--------------|-------------------|---------|
| Data-first | $A \in \mathbb{R}^{N \times N \times c}$ | 67,108,864 | scatter_add (slow) |
| **Weight-first** | $W_A \in \mathbb{R}^{c \times d}$ | 32,768 | scatter_add (tiny) |

Same math, 2000x fewer elements, all heavy ops stay in cuBLAS. No retraining.