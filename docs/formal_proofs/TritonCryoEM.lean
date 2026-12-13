import Lean

open Lean Grind

namespace TritonCryoEM

variable {R : Type} [CommRing R]

/- ============================================================================
   A. Exact Abelian-Fiber Trigonometric Rank-(2, 3) CTF-Defocus Separation
      (with explicit unit-circle necessity axiom `cos^2 + sin^2 = 1`)
   ============================================================================ -/

structure Trig (R : Type) [CommRing R] where
  sin : R → R
  cos : R → R
  sin_add : ∀ x y,
    sin (x + y) = sin x * cos y + cos x * sin y
  cos_add : ∀ x y,
    cos (x + y) = cos x * cos y - sin x * sin y
  circle : ∀ x, cos x ^ 2 + sin x ^ 2 = 1

def ctf (t : Trig R) (a b x : R) : R :=
  a * t.cos x + b * t.sin x

theorem phase_residual
    (c yr yi sr si pc ps : R)
    (hphase : pc ^ 2 + ps ^ 2 = 1) :
    (yr - c * (pc * sr + ps * si)) ^ 2 +
      (yi - c * (pc * si - ps * sr)) ^ 2 =
    yr ^ 2 + yi ^ 2 + c ^ 2 * (sr ^ 2 + si ^ 2) -
      2 * c *
        (yr * (pc * sr + ps * si) +
          yi * (pc * si - ps * sr)) := by
  grind

theorem astigmatic_ctf_defocus_rank2_3_factorization
    (t : Trig R)
    (a b x d half yr yi sr si pc ps : R)
    (hhalf : 2 * half = 1)
    (hphase : pc ^ 2 + ps ^ 2 = 1) :
    let A := a * t.cos x + b * t.sin x
    let B := b * t.cos x - a * t.sin x
    let D :=
      (A ^ 2 + B ^ 2) +
      (A ^ 2 - B ^ 2) * t.cos (d + d) +
      (2 * A * B) * t.sin (d + d)
    let C := ctf t a b (x + d)
    let tr := pc * sr + ps * si
    let ti := pc * si - ps * sr
    C = A * t.cos d + B * t.sin d ∧
    C ^ 2 = half * D ∧
    (yr - C * tr) ^ 2 + (yi - C * ti) ^ 2 =
      yr ^ 2 + yi ^ 2 +
      half * D * (sr ^ 2 + si ^ 2) -
      2 * (A * t.cos d + B * t.sin d) *
        (yr * tr + yi * ti) := by
  dsimp only
  have hc := t.cos_add x d
  have hs := t.sin_add x d
  have hdc := t.cos_add d d
  have hds := t.sin_add d d
  have hn := t.circle d
  have h2 :
      ctf t a b (x + d) =
      (a * t.cos x + b * t.sin x) * t.cos d +
      (b * t.cos x - a * t.sin x) * t.sin d := by
    unfold ctf
    grind
  have h3 :
      2 * (ctf t a b (x + d)) ^ 2 =
      ((a * t.cos x + b * t.sin x) ^ 2 +
        (b * t.cos x - a * t.sin x) ^ 2) +
      ((a * t.cos x + b * t.sin x) ^ 2 -
        (b * t.cos x - a * t.sin x) ^ 2) *
        t.cos (d + d) +
      (2 * (a * t.cos x + b * t.sin x) *
        (b * t.cos x - a * t.sin x)) * t.sin (d + d) := by
    rw [h2]
    grind
  have hsq :
      (ctf t a b (x + d)) ^ 2 =
      half *
        (((a * t.cos x + b * t.sin x) ^ 2 +
            (b * t.cos x - a * t.sin x) ^ 2) +
          ((a * t.cos x + b * t.sin x) ^ 2 -
            (b * t.cos x - a * t.sin x) ^ 2) *
            t.cos (d + d) +
          (2 * (a * t.cos x + b * t.sin x) *
            (b * t.cos x - a * t.sin x)) * t.sin (d + d)) := by
    grind
  refine ⟨h2, hsq, ?_⟩
  rw [phase_residual
    (ctf t a b (x + d)) yr yi sr si pc ps hphase, hsq, h2]

/- ============================================================================
   B. Integer & Non-Integer Floor Reflection Branches and Friedel-Folded
      3D Signed-Permutation Tent Commutation (`SO(3, Z)` Cubic Collapse)
   ============================================================================ -/

theorem reflected_floor_cell (d b r : Int)
    (hd : 0 < d) (hr : 0 ≤ r) (hlt : r < d) :
    (-(d * b + r)) / d = (if r = 0 then -b else -b - 1) ∧
    (-(d * b + r)) % d = (if r = 0 then 0 else d - r) := by
  by_cases h : r = 0
  · simp only [h, if_pos rfl]
    apply (Int.ediv_emod_unique hd).2
    constructor
    · grind
    · omega
  · simp only [if_neg h]
    apply (Int.ediv_emod_unique hd).2
    constructor
    · grind
    · omega

abbrev I3 := Int × (Int × Int)

def neg3 (p : I3) : I3 :=
  (-p.1, -p.2.1, -p.2.2)

def tentN (d : Nat) (p v : Int) : Nat :=
  d - (p - (d : Int) * v).natAbs

theorem tentN_reflect (d : Nat) (p v : Int) :
    tentN d (-p) (-v) = tentN d p v := by
  have h :
      -p - (d : Int) * (-v) = -(p - (d : Int) * v) := by
    grind
  simp only [tentN, h, Int.natAbs_neg]

def signed (b : Bool) (p : Int) : Int :=
  if b then -p else p

def sign3 (s : Bool × (Bool × Bool)) (p : I3) : I3 :=
  (signed s.1 p.1,
   signed s.2.1 p.2.1,
   signed s.2.2 p.2.2)

def tent3 (d : Nat) (p v : I3) : Nat :=
  tentN d p.1 v.1 *
  tentN d p.2.1 v.2.1 *
  tentN d p.2.2 v.2.2

theorem tentN_signed (d : Nat) (s : Bool) (p v : Int) :
    tentN d (signed s p) (signed s v) = tentN d p v := by
  cases s <;> simp [signed, tentN_reflect]

theorem tent3_signed
    (d : Nat) (s : Bool × (Bool × Bool)) (p v : I3) :
    tent3 d (sign3 s p) (sign3 s v) = tent3 d p v := by
  simp only [tent3, sign3, tentN_signed]

theorem tent3_neg (d : Nat) (p v : I3) :
    tent3 d (neg3 p) (neg3 v) = tent3 d p v := by
  simp only [tent3, neg3, tentN_reflect]

inductive AxisPerm where
  | xyz | xzy | yxz | yzx | zxy | zyx

def perm3 : AxisPerm → I3 → I3
  | .xyz, p => p
  | .xzy, p => (p.1, p.2.2, p.2.1)
  | .yxz, p => (p.2.1, p.1, p.2.2)
  | .yzx, p => (p.2.1, p.2.2, p.1)
  | .zxy, p => (p.2.2, p.1, p.2.1)
  | .zyx, p => (p.2.2, p.2.1, p.1)

theorem tent3_permute
    (d : Nat) (a : AxisPerm) (p v : I3) :
    tent3 d (perm3 a p) (perm3 a v) = tent3 d p v := by
  cases a <;> simp only [perm3, tent3] <;> grind

def conj2 (z : Int × Int) : Int × Int :=
  (z.1, -z.2)

def interpolateN (d : Nat) (q : I3) (f : I3 → Int × Int) :
    List I3 → Int × Int
  | [] => (0, 0)
  | v :: vs =>
    let w : Int := tent3 d q v
    let z := interpolateN d q f vs
    (w * (f v).1 + z.1, w * (f v).2 + z.2)

theorem interpolateN_friedel
    (d : Nat) (q : I3) (f : I3 → Int × Int)
    (hf : ∀ v, f (neg3 v) = conj2 (f v))
    (vs : List I3) :
    interpolateN d (neg3 q) f (vs.map neg3) =
    conj2 (interpolateN d q f vs) := by
  induction vs with
  | nil => simp [interpolateN, conj2]
  | cons v vs ih =>
    simp only [
      List.map_cons, interpolateN, tent3_neg, hf, ih, conj2
    ]
    apply Prod.ext <;> simp only [Prod.fst, Prod.snd] <;> grind

theorem friedel_tent_signed_reflection_commutation
    (d : Nat) (a : AxisPerm) (s : Bool × (Bool × Bool))
    (p v : I3) (f : I3 → Int × Int)
    (hf : ∀ w, f (neg3 w) = conj2 (f w))
    (vs : List I3) :
    tent3 d (sign3 s (perm3 a p)) (sign3 s (perm3 a v)) =
      tent3 d p v ∧
    interpolateN d (neg3 p) f (vs.map neg3) =
      conj2 (interpolateN d p f vs) := by
  constructor
  · rw [tent3_signed, tent3_permute]
  · exact interpolateN_friedel d p f hf vs

/- ============================================================================
   C. Sub-Markovian Stencil Coverage Majorizer Sum-of-Squares Certificate
      (`D_cov - P^dagger W P >= 0` whenever `w >= 0` and row mass `<= 1`)
   ============================================================================ -/

abbrev Sample (R : Type) := R × (R × R)

def sqnorm (z : R × R) : R :=
  z.1 * z.1 + z.2 * z.2

def mass : List (Sample R) → R
  | [] => 0
  | a :: xs => a.1 + mass xs

def meanRe : List (Sample R) → R
  | [] => 0
  | a :: xs => a.1 * a.2.1 + meanRe xs

def meanIm : List (Sample R) → R
  | [] => 0
  | a :: xs => a.1 * a.2.2 + meanIm xs

def energy : List (Sample R) → R
  | [] => 0
  | a :: xs => a.1 * sqnorm a.2 + energy xs

def pairWith (z : R × R) : List (Sample R) → R
  | [] => 0
  | a :: xs =>
    a.1 * sqnorm (z.1 - a.2.1, z.2 - a.2.2) +
    pairWith z xs

def pairs : List (Sample R) → R
  | [] => 0
  | a :: xs => a.1 * pairWith a.2 xs + pairs xs

theorem pairWith_expansion (z : R × R) (xs : List (Sample R)) :
    pairWith z xs =
      mass xs * sqnorm z -
      2 * z.1 * meanRe xs -
      2 * z.2 * meanIm xs + energy xs := by
  induction xs with
  | nil =>
    simp only [pairWith, mass, meanRe, meanIm, energy]
    grind
  | cons a xs ih =>
    simp only [pairWith, mass, meanRe, meanIm, energy, sqnorm] at *
    grind

theorem pairwise_variance (xs : List (Sample R)) :
    mass xs * energy xs -
      (meanRe xs * meanRe xs + meanIm xs * meanIm xs) =
    pairs xs := by
  induction xs with
  | nil =>
    simp only [mass, meanRe, meanIm, energy, pairs]
    grind
  | cons a xs ih =>
    have hp := pairWith_expansion a.2 xs
    simp only [mass, meanRe, meanIm, energy, pairs, sqnorm] at *
    grind

structure NonnegLaws (R : Type) [CommRing R] [LE R] where
  zero : (0 : R) ≤ 0
  add : ∀ {a b : R}, 0 ≤ a → 0 ≤ b → 0 ≤ a + b
  mul : ∀ {a b : R}, 0 ≤ a → 0 ≤ b → 0 ≤ a * b
  square : ∀ a : R, 0 ≤ a * a
  sub_of_le : ∀ {a b : R}, a ≤ b → 0 ≤ b - a

def weightsOK [LE R] : List (Sample R) → Prop
  | [] => True
  | a :: xs => 0 ≤ a.1 ∧ weightsOK xs

theorem norm_nonneg [LE R]
    (O : NonnegLaws R) (z : R × R) :
    0 ≤ sqnorm z :=
  O.add (O.square z.1) (O.square z.2)

theorem energy_nonneg [LE R] (O : NonnegLaws R) :
    ∀ xs : List (Sample R), weightsOK xs → 0 ≤ energy xs := by
  intro xs
  induction xs with
  | nil =>
    intro _
    exact O.zero
  | cons a xs ih =>
    intro hw
    exact O.add
      (O.mul hw.1 (norm_nonneg O a.2))
      (ih hw.2)

theorem pairWith_nonneg [LE R]
    (O : NonnegLaws R) (z : R × R) :
    ∀ xs : List (Sample R), weightsOK xs → 0 ≤ pairWith z xs := by
  intro xs
  induction xs with
  | nil =>
    intro _
    exact O.zero
  | cons a xs ih =>
    intro hw
    exact O.add
      (O.mul hw.1 (norm_nonneg O _))
      (ih hw.2)

theorem pairs_nonneg [LE R] (O : NonnegLaws R) :
    ∀ xs : List (Sample R), weightsOK xs → 0 ≤ pairs xs := by
  intro xs
  induction xs with
  | nil =>
    intro _
    exact O.zero
  | cons a xs ih =>
    intro hw
    exact O.add
      (O.mul hw.1 (pairWith_nonneg O a.2 xs hw.2))
      (ih hw.2)

def gap (xs : List (Sample R)) : R :=
  energy xs - (meanRe xs * meanRe xs + meanIm xs * meanIm xs)

def sos (xs : List (Sample R)) : R :=
  (1 - mass xs) * energy xs + pairs xs

theorem submarkov_row_certificate [LE R]
    (O : NonnegLaws R) (xs : List (Sample R))
    (hw : weightsOK xs) (hs : mass xs ≤ 1) :
    gap xs = sos xs ∧ 0 ≤ gap xs := by
  have hp := pairwise_variance xs
  have he : gap xs = sos xs := by
    unfold gap sos
    grind
  refine ⟨he, ?_⟩
  rw [he]
  unfold sos
  exact O.add
    (O.mul (O.sub_of_le hs) (energy_nonneg O xs hw))
    (pairs_nonneg O xs hw)

abbrev Row (R : Type) := R × List (Sample R)

def totalGap : List (Row R) → R
  | [] => 0
  | a :: rows => a.1 * gap a.2 + totalGap rows

def totalSOS : List (Row R) → R
  | [] => 0
  | a :: rows => a.1 * sos a.2 + totalSOS rows

def rowsOK [LE R] : List (Row R) → Prop
  | [] => True
  | a :: rows =>
    0 ≤ a.1 ∧ weightsOK a.2 ∧ mass a.2 ≤ 1 ∧ rowsOK rows

theorem submarkov_coverage_majorizer_psd [LE R]
    (O : NonnegLaws R) :
    ∀ rows : List (Row R), rowsOK rows →
      totalGap rows = totalSOS rows ∧ 0 ≤ totalGap rows := by
  intro rows
  induction rows with
  | nil =>
    intro _
    constructor
    · rfl
    · exact O.zero
  | cons a rows ih =>
    intro hw
    rcases hw with ⟨ha, hweights, hmass, hrest⟩
    have hr := submarkov_row_certificate O a.2 hweights hmass
    have ht := ih hrest
    constructor
    · simp only [totalGap, totalSOS]
      rw [hr.1, ht.1]
    · exact O.add (O.mul ha hr.2) ht.2

/- ============================================================================
   D. Orthogonal Real-Hermitian Annular Nuisance Deflation Projector
      (Self-Adjointness, Idempotence `P^2 = P`, and Nuisance Annihilation)
   ============================================================================ -/

structure DeflationData (R V B : Type) [CommRing R] where
  vzero : V
  bzero : B
  vsub : V → V → V
  bsub : B → B → B
  vsub_self : ∀ x, vsub x x = vzero
  vsub_zero : ∀ x, vsub x vzero = x
  bsub_self : ∀ x, bsub x x = bzero

  up : B → V
  down : V → B
  up_zero : up bzero = vzero
  down_sub : ∀ x y,
    down (vsub x y) = bsub (down x) (down y)
  orthonormal : ∀ b, down (up b) = b

  ipv : V → V → R
  ipb : B → B → R
  ipv_symm : ∀ x y, ipv x y = ipv y x
  ipb_symm : ∀ x y, ipb x y = ipb y x
  ipv_sub_left : ∀ x y z,
    ipv (vsub x y) z = ipv x z - ipv y z
  adjoint : ∀ b v, ipv (up b) v = ipb b (down v)

def annularProjector {V B : Type}
    (d : DeflationData R V B) (v : V) : V :=
  d.vsub v (d.up (d.down v))

theorem parity_woodbury_annular_projector
    {V B : Type} (d : DeflationData R V B) :
    (∀ x y,
      d.ipv (annularProjector d x) y =
      d.ipv x (annularProjector d y)) ∧
    (∀ v,
      annularProjector d (annularProjector d v) =
      annularProjector d v) ∧
    (∀ b, annularProjector d (d.up b) = d.vzero) := by
  constructor
  · intro x y
    have hxy :
        d.ipv (annularProjector d x) y =
        d.ipv x y - d.ipb (d.down x) (d.down y) := by
      simp only [annularProjector, d.ipv_sub_left, d.adjoint]
    have hyx :
        d.ipv x (annularProjector d y) =
        d.ipv x y - d.ipb (d.down x) (d.down y) := by
      calc
        d.ipv x (annularProjector d y) =
            d.ipv (annularProjector d y) x :=
          d.ipv_symm _ _
        _ = d.ipv y x - d.ipb (d.down y) (d.down x) := by
          simp only [annularProjector, d.ipv_sub_left, d.adjoint]
        _ = d.ipv x y - d.ipb (d.down x) (d.down y) := by
          rw [
            d.ipv_symm y x,
            d.ipb_symm (d.down y) (d.down x)
          ]
    exact hxy.trans hyx.symm
  constructor
  · intro v
    simp only [
      annularProjector, d.down_sub, d.orthonormal,
      d.bsub_self, d.up_zero, d.vsub_zero
    ]
  · intro b
    simp only [annularProjector, d.orthonormal, d.vsub_self]

end TritonCryoEM
