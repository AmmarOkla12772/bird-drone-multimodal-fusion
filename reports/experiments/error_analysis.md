# Error Analysis and Failure Mode Investigation (Held-Out Test Split)

- **Synchronized Held-Out Test Observations:** 668
- **Fused Test Errors:** 36 (5.39%)
- **Visual Errors Rescued by Kinematics:** 4
- **Kinematic Errors Rescued by Vision:** 71

---

### Case 1: False Positive: Bird Misclassified as Drone
- **Dataset / Video / Frame:** `svanstrom` | `IR_BIRD_036` | frame `116` (`IR`, raw box `19.0x9.1` px)
- **Ground Truth:** `bird` | **Fused Prediction:** `drone`
- **Confidences:** Visual = `0.998`, Motion = `0.937`, Fused = `0.980`

**Empirical Diagnosis:**
Target spans 19.0x9.1 px in IR imagery. Measured 10-frame causal trajectory exhibits normalized speed=0.0422 diag/s, turn_rate=1.78 rad/s, straightness=0.990, hover_fraction=0.00, and aspect-ratio CV=0.034. False Positive (true bird predicted as drone, P_vis=0.998, P_mot=0.937, P_fused=0.980): Low wingbeat aspect variation (cv=0.034) and compact silhouette in thermal infrared imagery caused visual features and linear non-flapping gliding to cross the drone threshold.

---

### Case 2: False Negative: Drone Misclassified as Bird
- **Dataset / Video / Frame:** `svanstrom` | `V_DRONE_009` | frame `266` (`RGB`, raw box `24.1x18.6` px)
- **Ground Truth:** `drone` | **Fused Prediction:** `bird`
- **Confidences:** Visual = `0.000`, Motion = `0.819`, Fused = `0.246`

**Empirical Diagnosis:**
Target spans 24.1x18.6 px in RGB imagery. Measured 10-frame causal trajectory exhibits normalized speed=0.0562 diag/s, turn_rate=7.19 rad/s, straightness=0.987, hover_fraction=0.30, and aspect-ratio CV=0.039. False Negative (true drone predicted as bird, P_vis=0.000, P_mot=0.819, P_fused=0.246): Small 24x19 px footprint obscured rotor geometry in RGB imagery (P_vis=0.000); although kinematics correctly leaned drone (P_mot=0.819), visual weight dominated fixed fusion.

---

### Case 3: Fusion Rescue: Vision Corrected by Kinematics
- **Dataset / Video / Frame:** `svanstrom` | `IR_BIRD_078` | frame `271` (`IR`, raw box `13.9x10.9` px)
- **Ground Truth:** `bird` | **Fused Prediction:** `bird`
- **Confidences:** Visual = `0.696`, Motion = `0.000`, Fused = `0.487`

**Empirical Diagnosis:**
Target spans 13.9x10.9 px in IR imagery. Measured 10-frame causal trajectory exhibits normalized speed=0.0830 diag/s, turn_rate=0.06 rad/s, straightness=1.000, hover_fraction=0.00, and aspect-ratio CV=0.027. Modality Conflict Resolved by Kinematics: Visual classifier misclassified this bird (P_vis=0.696), whereas causal motion dynamics assigned P_mot=0.000, pulling P_fused=0.487 correctly back to bird.

---

### Case 4: Fusion Rescue: Motion Corrected by Vision
- **Dataset / Video / Frame:** `svanstrom` | `IR_BIRD_029` | frame `281` (`IR`, raw box `17.4x14.3` px)
- **Ground Truth:** `bird` | **Fused Prediction:** `bird`
- **Confidences:** Visual = `0.000`, Motion = `0.999`, Fused = `0.300`

**Empirical Diagnosis:**
Target spans 17.4x14.3 px in IR imagery. Measured 10-frame causal trajectory exhibits normalized speed=0.0089 diag/s, turn_rate=3.93 rad/s, straightness=0.948, hover_fraction=0.90, and aspect-ratio CV=0.004. Modality Conflict Resolved by Appearance: Kinematic classifier misclassified this bird (P_mot=0.999) due to atypical local trajectory dynamics, whereas visual features assigned P_vis=0.000, anchoring P_fused=0.300 to bird.

---

### Case 5: High-Confidence Joint Modality Error
- **Dataset / Video / Frame:** `svanstrom` | `IR_BIRD_032` | frame `141` (`IR`, raw box `23.0x15.0` px)
- **Ground Truth:** `bird` | **Fused Prediction:** `drone`
- **Confidences:** Visual = `0.999`, Motion = `0.797`, Fused = `0.938`

**Empirical Diagnosis:**
Target spans 23.0x15.0 px in IR imagery. Measured 10-frame causal trajectory exhibits normalized speed=0.0964 diag/s, turn_rate=44.98 rad/s, straightness=0.194, hover_fraction=0.00, and aspect-ratio CV=0.126. Correlated Dual-Modality Error (true bird predicted as drone with P_vis=0.999, P_mot=0.797, P_fused=0.938): Both spatial appearance and local 10-frame kinematics aligned on the wrong class, typically caused by extended bird gliding in cluttered low-SNR backgrounds or smooth long-range drone cruising.

---

### Case 6: Additional False Positive: Bird Misclassified as Drone
- **Dataset / Video / Frame:** `svanstrom` | `V_BIRD_014` | frame `11` (`RGB`, raw box `28.0x25.0` px)
- **Ground Truth:** `bird` | **Fused Prediction:** `drone`
- **Confidences:** Visual = `0.979`, Motion = `0.464`, Fused = `0.824`

**Empirical Diagnosis:**
Target spans 28.0x25.0 px in RGB imagery. Measured 10-frame causal trajectory exhibits normalized speed=0.1259 diag/s, turn_rate=19.72 rad/s, straightness=0.775, hover_fraction=0.00, and aspect-ratio CV=0.073. False Positive (true bird predicted as drone, P_vis=0.979, P_mot=0.464, P_fused=0.824): Low wingbeat aspect variation (cv=0.073) and compact silhouette in distant RGB optical imagery caused visual features and erratic high-turn-rate maneuvers resembling agile quadrotor banking to cross the drone threshold.

---

### Case 7: Additional False Negative: Drone Misclassified as Bird
- **Dataset / Video / Frame:** `svanstrom` | `IR_DRONE_042` | frame `300` (`IR`, raw box `15.0x10.0` px)
- **Ground Truth:** `drone` | **Fused Prediction:** `bird`
- **Confidences:** Visual = `0.000`, Motion = `0.835`, Fused = `0.251`

**Empirical Diagnosis:**
Target spans 15.0x10.0 px in IR imagery. Measured 10-frame causal trajectory exhibits normalized speed=0.0836 diag/s, turn_rate=2.80 rad/s, straightness=0.958, hover_fraction=0.00, and aspect-ratio CV=0.008. False Negative (true drone predicted as bird, P_vis=0.000, P_mot=0.835, P_fused=0.251): Small 15x10 px footprint obscured rotor geometry in IR imagery (P_vis=0.000); although kinematics correctly leaned drone (P_mot=0.835), visual weight dominated fixed fusion.

---
