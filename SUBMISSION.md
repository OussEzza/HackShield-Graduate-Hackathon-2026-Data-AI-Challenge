# Checklist de rendu — Squad ONEX (`BRANCH_ONEX`)

## A remettre

- [x] depot lisible avec instructions d'installation (`README.md`, `pyproject.toml`, `requirements.txt`) ;
- [x] prototype executable sur au moins un dossier complet (`CLM-DEMO-001` et `CLM-SYN-001..004`) ;
- [x] schema ou contrat de l'EvidenceStore (`contracts/evidence-store.schema.json` + validation `jsonschema`) ;
- [x] au moins une decision avec citations verifiables (`results/example-decision.json`) ;
- [x] score de fraude et explication des signaux (`src/vericlaim/analysis/fraud_engine.py`) ;
- [x] cas d'erreur ou de revue humaine (`CLM-SYN-002`, `CLM-SYN-003` + 10 perturbations testees) ;
- [x] evaluation avec protocole et chiffres (`results/evaluation-summary.json`, `results/evaluation-report.md`) ;
- [x] limites, cout, latence et risques documentes (`README.md`, `report/Rapport_VeriClaim_ONEX.pdf`) ;
- [ ] presentation de 5 a 8 minutes (a presenter lors de la soutenance, appuyee sur le Portail Web AXA VeriClaim, l'UI Streamlit et le rapport PDF) ;
- [x] aucune donnee personnelle ni secret dans le depot (verifie via `bandit`, `.gitignore` et audit Git).

## Format de demonstration

1. Presenter le dossier entrant (`CLM-SYN-001` ou declaration personnalisee photo + devis PDF dans le Portail Web AXA VeriClaim `http://127.0.0.1:8000`).
2. Montrer les sorties des specialistes et l'`EvidenceStore` avec les identifiants `ev-*` (onglets `Synthese & Pieces`, `Audit Technique`, `Garanties & Contrat`, `Similaires (3)`).
3. Afficher la decision, les citations verifiees `C-*`/`ev-*`, le score de fraude et l'`Assistant IA` ancre sur l'`EvidenceStore`.
4. Executer un cas degrade (`CLM-SYN-002`, `CLM-SYN-003` ou le *Laboratoire de resilience* en 1 clic) et valider une decision gestionnaire dans le tiroir `Statuer` (PV PDF / Imprimer, Export JSON, Copier).

## Questions de soutenance

- **Quelle partie est deterministe et quelle partie est probabiliste ?**
  L'orchestration, la validation securite, le schema `EvidenceStore`, la verification des clauses et des citations, l'arbitre aveugle (`BlindArbiter`) et le calcul de score pondere sont deterministes. Le RAG hybride (BM25 + TF-IDF + RRF), les modeles multimodaux optionnels (`Gemini`, `Groq`, `Ollama`, `OpenAI`), le detecteur `YOLOv8 ONNX` (et son repli OpenCV) sont les briques probabilistes/approximatives.
- **Comment empechez-vous l'arbitre d'utiliser une piece brute ?**
  `BlindArbiter` (`src/vericlaim/decision/arbiter.py`) n'accepte en entree que l'`EvidenceStore` valide et les sorties structurees d'analyse ; un test AST (`tests/test_blind_arbiter.py`) garantit l'absence d'imports `os`, `pathlib`, `PIL`, `cv2`, `pdfplumber`, et un test d'execution supprime physiquement le repertoire des pieces brutes avant d'appeler l'arbitre.
- **Comment detectez-vous une citation inventee ?**
  `validate_decision_citations` (`src/vericlaim/decision/citation_validator.py`) verifie que chaque `ev-*` figure dans `evidence_store.evidences` et chaque `C-*` dans les clauses parsees de `auto-policy-synthetic.md`. En cas d'anomalie, la decision est rejetee (`citation_invalid`) et bascule en `human_review`.
- **Quels cas doivent obligatoirement etre transmis a un humain ?**
  Pieces manquantes (`C-03`), risque de fraude eleve (`>= 0.60`, `C-04` -> `fraud_review`), risque modere (`0.30..0.59`), incoherences entre modalites, confiance d'extraction `< 0.70`, images floues/corrompues (`low_quality`), fichiers invalides/malveillants (`invalid_input`) ou citations invalides (`citation_invalid`).
- **Qu'avez-vous mesure, et quelles erreurs restent non mesurees ?**
  Nous avons mesure l'exactitude de decision/routage, le taux de revue humaine, precision/rappel/F1 de revue fraude, exact-match d'extraction, validite des citations, latences (moyenne, p50, p95) et taux de sorties invalides sur les 4 cas officiels, 13 cas holdout (PDF/PNG generes) et 10 perturbations, ainsi que la detection d'objets YOLOv8n sur VehiDE (2 322 images de validation, 6 030 instances, mAP@0.5 = 42,1 %, latence CPU ONNX = 1 409 ms). L'evaluation de bout en bout sur dossiers reels d'assureur anonymises (hors donnees synthetiques) reste a mesurer.
