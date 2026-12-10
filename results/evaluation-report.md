# Evaluation Reproductible VeriClaim — Squad ONEX

## 1. Jeu synthetique officiel (`data/synthetic-dataset/`, n=4)

- Exactitude des decisions : **100.0%**
- Exactitude du routage : **100.0%**
- Taux de revue humaine : **50.0%**
- Citations valides : **100.0%**
- Latence moyenne / p95 : **12.07 ms** / **16.66 ms**

| Dossier | Attendu | Obtenu | Route | Fraude | Montant | Citations requises OK |
| --- | --- | --- | --- | --- | --- | --- |
| `CLM-SYN-001` | `covered` / `automatic` | `covered` | `automatic` | 0.05 (`low`) | 1550.0 | Oui |
| `CLM-SYN-002` | `undetermined` / `human_review` | `undetermined` | `human_review` | 0.20 (`unknown`) | None | Oui |
| `CLM-SYN-003` | `undetermined` / `fraud_review` | `undetermined` | `fraud_review` | 1.00 (`high`) | None | Oui |
| `CLM-SYN-004` | `not_covered` / `automatic` | `not_covered` | `automatic` | 0.16 (`low`) | 0.0 | Oui |

## 2. Jeu Holdout synthetique independant (PDF + PNG generes, n=13)

- Exactitude des decisions : **92.3%**
- Exactitude du routage : **92.3%**
- Taux de revue humaine : **46.2%**
- Fraude — Precision: **1.00**, Rappel: **1.00**, F1: **1.00**
- Extraction exact-match (date + montant devis) : **100.0%**
- Latence moyenne / p95 : **37.15 ms** / **83.22 ms**

## 3. Suite de perturbations & robustesse (n=10)

- Routage prudent exact : **100.0%**
- Taux de sortie invalide : **0.0%**
- Citations valides : **100.0%**

## 4. Detecteur visuel YOLOv8n entraine sur VehiDE (Colab T4 GPU -> ONNX CPU)

- Jeu : **11607** images train, **2322** images val (**6030** instances, **7** classes)
- Validation globale : Precision **51.8%**, Rappel **42.4%**, mAP@0.5 **42.1%**, mAP@0.5:0.95 **25.9%**
- Latence d'inference : **3.3 ms** (Tesla T4 GPU) | **1409.21 ms** (ONNX Runtime CPU local)