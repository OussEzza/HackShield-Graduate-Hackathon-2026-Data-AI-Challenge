# VeriClaim — Prototype de Triage et d'Arbitrage Automobile (Squad ONEX)

**HackShield Graduate Hackathon E2 — Track Data & IA (2026)**
**Branche de rendu :** `BRANCH_ONEX`

VeriClaim est un prototype modulaire de traitement de sinistres automobiles qui transforme un dossier entrant (formulaire JSON, images de dommages SVG/PNG/JPEG, devis de réparation PDF/TXT et contrat d'assurance) en une décision explicable, vérifiable et strictement traçable (`covered`, `not_covered`, `human_review`), accompagnée d'un score de risque de fraude explicable et d'un projet de courrier.

Documentation de cadrage du kit de départ conservée à la racine :
[BRIEF.md](BRIEF.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [DATASETS.md](DATASETS.md) · [EVALUATION.md](EVALUATION.md) · [EVALUATOR_GUIDE.md](EVALUATOR_GUIDE.md) · [RESULTS_EXPECTATIONS.md](RESULTS_EXPECTATIONS.md) · [SUBMISSION.md](SUBMISSION.md) · [COLLABORATION.md](COLLABORATION.md)

---

## Architecture et flux de traitement

L'orchestrateur ([`VeriClaimOrchestrator`](src/vericlaim/pipeline/orchestrator.py)) est entièrement écrit en Python déterministe : aucun modèle de langage ne décide dynamiquement quelles étapes de sécurité ou de validation sont exécutées.

```text
Dossier entrant (JSON + images + devis PDF/TXT)
   |
   v
Validation securite & schema (extensions, MIME, magic bytes, anti-traversee)
   |
   v
Classification deterministe (domaine auto + modalites)
   |
   +---------------------------+---------------------------+
   v                           v                           v
FormExtractor           ImageExtractor              DocumentExtractor
(formulaire JSON)       (SVG defusedxml /           (PDF pdfplumber /
                         OpenCV qualite + CV)        TXT devis)
   +---------------------------+---------------------------+
                               |
                               v
             EvidenceStore (valide vs evidence-store.schema.json)
                               |
            +------------------+------------------+
            v                                     v
      PolicyAnalyzer                        ConsistencyAuditor
   (BM25+TF-IDF+RRF + C-01..05)          (dates, montants, zones)
            |                                     |
            +------------------+------------------+
                               v
                        FraudRiskEngine
                (signaux ponderes & explicables)
                               |
                               v
                         BlindArbiter
        (AUCUN acces aux fichiers bruts ; citations ev-*/C-* verifiees)
                               |
            +------------------+------------------+
            v                  v                  v
         covered          not_covered        human_review / fraud_review
                               |
                               v
             Courrier assure + Telemetrie + Portail Web AXA (FastAPI) / Streamlit
```

### Garanties architecturales non négociables

1. **Frontière `EvidenceStore` :** Toutes les preuves extraites sont normalisées selon [contracts/evidence-store.schema.json](contracts/evidence-store.schema.json) (`ev-[a-z0-9-]+`) et validées par `jsonschema` Draft 2020-12 avant arbitrage.
2. **Arbitre aveugle (`BlindArbiter`) :** [src/vericlaim/decision/arbiter.py](src/vericlaim/decision/arbiter.py) n'importe aucune bibliothèque d'accès disque ou média (`os`, `pathlib`, `PIL`, `cv2`, `pdfplumber`) et ne reçoit que l'`EvidenceStore` et les résultats structurés d'analyse. Ce point est vérifié par test AST et par test d'exécution après suppression des pièces brutes.
3. **Contrôle strict des citations :** [src/vericlaim/decision/citation_validator.py](src/vericlaim/decision/citation_validator.py) rejette toute décision citant un `evidence_id` ou une clause `C-*` inexistant(e) (`citation_invalid`) et bascule en mode sûr (`human_review`).
4. **IA Multimodale & repli local reproductible :** Le chemin par défaut (`LLM_PROVIDER=local`) fonctionne sans clé API ni GPU, à coût nul. Lorsque configuré via `.env` ou depuis le portail web, **Gemini Multimodal** (`gemini-3.5-flash-lite`), **Groq**, **Ollama** ou **OpenAI** assurent l'analyse réelle de photos, de devis PDF scannés et la rédaction de courriers avec validation Pydantic stricte. En vision locale sur CPU, **`YOLOv8VehiDEVisionProvider`** (`onnxruntime`) charge directement les poids `models/vehide_yolov8.onnx` entraînés sur VehiDE (voir `notebooks/train_vehide_yolov8_colab.ipynb`).

---

## Technologies utilisées

- **Python 3.11–3.14 (testé sur 3.13 Windows & Linux)**, **Pydantic v2**, **pydantic-settings**, **jsonschema**
- **Portail Web AXA VeriClaim** (`src/vericlaim/web/` : HTML5 sémantique, CSS Design System AXA `#00008F` / `#FF1721`, ES6 Vanilla sans Node.js) servi directement par **FastAPI** + **Uvicorn**
- **API REST FastAPI** (`/docs`, déclaration par formulaire, upload sécurisé, simulations de résilience et métriques) + **Interface secondaire Streamlit** (`src/vericlaim/ui/streamlit_app.py`)
- **Gemini Multimodal (`gemini-3.5-flash-lite`) / Groq / Ollama / OpenAI-compatible** via `httpx` & `openai` (vision + PDF scannés + rédaction)
- **ONNX Runtime (`onnxruntime`)** + **YOLOv8** (inférence locale CPU sur poids VehiDE exportés depuis Google Colab)
- **pdfplumber** (extraction texte multi-pages de devis PDF) & **defusedxml** (analyse sécurisée SVG sans risque XXE)
- **OpenCV (`opencv-python-headless`)** + **Pillow** + **NumPy** (contrôle qualité netteté/luminosité/résolution et repli local)
- **RAG Contractuel Hybride (`policy_rag.py`)** : Okapi **BM25** + **TF-IDF (`scikit-learn`)** + **Reciprocal Rank Fusion (RRF)** + règles déterministes
- **pytest**, **Ruff**, **Bandit**, **pip-audit**, **Matplotlib**

---

## Structure du projet

```text
├── contracts/
│   └── evidence-store.schema.json     # Contrat JSON Schema officiel
├── data/
│   ├── sample-claim/                  # Dossier de demonstration CLM-DEMO-001
│   ├── synthetic-dataset/             # 4 dossiers synthetiques, polices et contrat C-01..C-05
│   └── vehide/README.md               # Instructions d'acquisition locale de VehiDE (Apache 2.0)
├── models/
│   ├── vehide_classes.json            # 7 classes VehiDE
│   └── vehide_yolov8.onnx             # Poids YOLOv8n entraines sur VehiDE (12,2 Mo, CPU ONNX)
├── notebooks/
│   └── train_vehide_yolov8_colab.ipynb # Notebook Colab GPU pour entrainer YOLOv8n sur VehiDE
├── report/
│   └── Rapport_VeriClaim_ONEX.pdf     # Rapport technique final
├── results/
│   ├── example-decision.json          # Sortie structuree CLM-SYN-001
│   ├── synthetic-decisions.json       # Decisions sur CLM-SYN-001..004
│   ├── evaluation-summary.json        # Metriques completes machine-readable
│   ├── evaluation-report.md           # Synthese lisible des evaluations
│   ├── vehide-training-metrics.json   # Metriques YOLOv8n VehiDE (Colab T4 + CPU ONNX)
│   └── figures/                       # Diagramme d'architecture et graphiques d'evaluation
├── src/vericlaim/
│   ├── analysis/                      # policy_rag.py, policy_engine.py, consistency_auditor.py, fraud_engine.py, claim_qa.py, similar_claims.py
│   ├── api/                           # app.py (FastAPI + serveur Portail Web AXA)
│   ├── decision/                      # arbiter.py, citation_validator.py, letter_generator.py
│   ├── evaluation/                    # benchmark_cases.py, runner.py
│   ├── extractors/                    # form, document, image, vehide_adapter
│   ├── ingestion/                     # loader, validator, classifier
│   ├── pipeline/                      # orchestrator.py
│   ├── providers/                     # base, local, gemini, openai/groq/ollama, yolo_onnx
│   ├── ui/                            # streamlit_app.py (interface secondaire)
│   ├── web/                           # Portail Web AXA VeriClaim (index.html, styles.css, app.js, assets/axa-logo.svg)
│   ├── config.py
│   ├── evidence_store.py
│   ├── logging_utils.py
│   ├── schemas.py
│   └── security.py
├── tests/                             # 34 tests automatises (pytest, dont tests adverses & equite)
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## Installation et configuration (Linux / macOS & Windows)

> **Prérequis :** Python **3.11 à 3.14** (recommandé : **3.13**, car `onnxruntime` ne publie pas encore de wheels pour Python 3.15). Aucun Node.js ni GPU requis.

### Linux / macOS (bash / zsh)

```bash
# 1. Cloner le fork sur la branche d'équipe
git clone -b BRANCH_ONEX https://github.com/OussEzza/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge.git
cd HackShield-Graduate-Hackathon-2026-Data-AI-Challenge

# 2. Créer l'environnement virtuel et installer les dépendances
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
# Alternative sans uv :
# python3.13 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"

# 3. Configurer les variables locales (aucune clé requise en mode local)
cp .env.example .env
```

### Windows (PowerShell)

```powershell
# 1. Cloner le fork sur la branche d'équipe
git clone -b BRANCH_ONEX https://github.com/OussEzza/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge.git
cd HackShield-Graduate-Hackathon-2026-Data-AI-Challenge

# 2. Créer l'environnement virtuel et installer les dépendances
uv venv --python 3.13 .venv
uv pip install --python .\.venv\Scripts\python.exe -e ".[dev]"
# Alternative sans uv :
# python -m venv .venv ; .\.venv\Scripts\Activate.ps1 ; pip install -e ".[dev]"

# 3. Configurer les variables locales (aucune clé requise en mode local)
Copy-Item .env.example .env
```

Le fichier `.env` reste strictement local et figure dans `.gitignore`. Par défaut, `LLM_PROVIDER=local` exécute toute la chaîne localement sur CPU sans appel réseau (avec `models/vehide_yolov8.onnx` inclus dans le dépôt). Pour activer Gemini Multimodal, renseignez `LLM_PROVIDER=gemini`, `GEMINI_MODEL=gemini-3.5-flash-lite` et `GEMINI_API_KEY` dans `.env` (ou directement en session via le bouton **Moteur IA** du portail web).

---

## Exécution de l'application, des tests et des évaluations

### 1. Lancer le Portail Web AXA VeriClaim + API REST (Recommandé — une seule commande)

**Linux / macOS :**
```bash
.venv/bin/python -m uvicorn vericlaim.api.app:app --host 127.0.0.1 --port 8000
```

**Windows (PowerShell) :**
```powershell
.\.venv\Scripts\python.exe -m uvicorn vericlaim.api.app:app --host 127.0.0.1 --port 8000
```

Puis ouvrez :
- **Portail Web AXA VeriClaim :** `http://127.0.0.1:8000`
- **Documentation OpenAPI / Swagger :** `http://127.0.0.1:8000/docs`

Le portail web comprend :
- **Poste Gestionnaire (Master → Detail) :** file des dossiers avec filtres, fiche dédiée plein écran sans défilement superflu, galerie visuelle avec boîtes **YOLOv8n**, jauge de vigilance fraude, **Assistant IA conversationnel** ancré sur l'`EvidenceStore` (tiroir latéral), onglet **Dossiers similaires** (similarité vectorielle TF-IDF + Cosinus), courrier assuré à en-tête AXA, tiroir latéral de **revue humaine** (`Valider la décision`, `PV PDF / Imprimer`, `Export JSON` et `Copier`) et onglet **Audit Technique (`EvidenceStore`)** ;
- **Laboratoire de résilience (1 clic) :** simulation en direct de pièce manquante (`C-03`), devis antidaté + montant gonflé (`C-04`) et photo PNG corrompue (`invalid_input`) ;
- **Déclarer un sinistre (assistant 3 étapes) :** sélection de police (catalogue ou police personnalisée), circonstances, glisser-déposer de photos et devis PDF/TXT ;
- **Performance & IA :** tableau de bord des métriques d'évaluation, mAP@0.5 par classe VehiDE et graphiques zoomables ;
- **Modales dédiées :** configuration en session des moteurs IA (**Local CPU**, **Gemini**, **Groq**, **Ollama**, **OpenAI**) et import de dossier `claim.json`.

Endpoints REST principaux : `GET /health`, `GET /cases`, `POST /claims/process`, `POST /claims/submit-form`, `POST /claims/upload`, plus les routes portail `/api/policies`, `/api/cases-catalog`, `/api/claims/process-case`, `/api/claims/perturb`, `/api/claims/submit-web`, `/api/claims/ask`, `/api/claims/similar`, `/api/evaluation`.

### 2. Lancer l'interface secondaire (Streamlit)

```bash
# Linux / macOS
.venv/bin/python -m streamlit run src/vericlaim/ui/streamlit_app.py

# Windows (PowerShell)
.\.venv\Scripts\python.exe -m streamlit run src/vericlaim/ui/streamlit_app.py
```

### 3. Lancer la suite de tests automatisés, la qualité et les métriques

```bash
# Linux / macOS
.venv/bin/pytest -v
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/bandit -r src -ll
.venv/bin/python -m vericlaim.evaluation

# Windows (PowerShell)
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\ruff.exe format --check src tests
.\.venv\Scripts\bandit.exe -r src -ll
.\.venv\Scripts\python.exe -m vericlaim.evaluation
```

---

## Résultats mesurés (synthèse)

Les mesures complètes sont enregistrées dans [results/evaluation-summary.json](results/evaluation-summary.json) et [results/evaluation-report.md](results/evaluation-report.md).

| Jeu de test | Cas | Exactitude décision | Exactitude routage | Taux revue humaine | Citations valides | Fraude F1 | Latence moy. / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Jeu synthétique officiel (`CLM-SYN-001..004`) | 4 | 100.0% | 100.0% | 50.0% | 100.0% | 1.00 | 12.07 ms / 16.66 ms |
| Jeu holdout synthétique (PDF + PNG générés) | 13 | 92.3% | 92.3% | 46.2% | 100.0% | 1.00 | 37.15 ms / 83.22 ms |
| Suite de perturbations & sécurité | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 1.00 | 54.51 ms / 121.75 ms |

### Détecteur visuel YOLOv8n entraîné sur VehiDE (Colab T4 GPU → ONNX CPU)

- **Jeu :** **11 607** images d'entraînement et **2 322** images de validation (**6 030** instances, **7** classes de dommages VehiDE, 25 époques en 1,57 h sur Tesla T4).
- **Performance globale :** Precision **51,8 %** | Rappel **42,4 %** | **mAP@0.5 = 42,1 %** | **mAP@0.5:0.95 = 25,9 %**.
- **Classes fortes vs. subtiles :** Vitrage brisé `vo_kinh` (**75,2 %** mAP@0.5) et pièce manquante `mat_bo_phan` (**60,0 %**) contre rayures `tray_son` (**25,7 %**) et bosses `mop_lom` (**21,5 %**), justifiant la revue humaine sur les sinistres ambigus.
- **Inférence locale CPU (`models/vehide_yolov8.onnx`, 12,2 Mo) :** **1 409 ms** en moyenne par photo via `onnxruntime` (`3,3 ms` sur GPU T4). Le modèle exporté est inclus directement dans le dépôt (`models/vehide_yolov8.onnx`) pour une exécution immédiate sur CPU sans GPU ni ré-entraînement.

*Note méthodologique : ces jeux comportent un nombre limité de cas synthétiques (4 cas de référence, 13 cas holdout, 10 perturbations) et valident la cohérence logicielle et contractuelle du prototype plutôt qu'une généralisation statistique en production.*

---

## Jeux de données et licences

- **Jeu synthétique fourni (`data/sample-claim/`, `data/synthetic-dataset/`) :** données fictives fournies avec le kit de départ, sans données personnelles.
- **VehiDE (recommandé pour la vision automobile) :** environ 13 945 photos haute résolution et >32 000 instances annotées sous licence **Apache 2.0** (source Kaggle, ~2.35 Go). Conformément aux consignes, le dataset brut n'est pas commité dans GitHub ; les instructions de téléchargement local figurent dans [data/vehide/README.md](data/vehide/README.md) et un adaptateur VIA JSON prêt pour l'entraînement GPU (Colab) est fourni dans [src/vericlaim/extractors/vehide_adapter.py](src/vericlaim/extractors/vehide_adapter.py).

---

## Limites connues

1. **Rappel sur dommages subtils en vision locale :** le modèle léger `YOLOv8n` (3,1 M paramètres) atteint 75,2 % mAP@0.5 sur vitrages brisés et 60,0 % sur pièces manquantes, mais reste limité à 21,5–25,7 % sur les bosses et rayures légères. Sans poids `.onnx` installés localement ni VLM externe, le système bascule sur l'heuristique OpenCV.
2. **Modalité audio :** le schéma `EvidenceStore` accepte `source_type="audio"`, mais la transcription vocale (Whisper) n'est pas activée dans cette version CPU afin de garantir une chaîne fiable, testée et rapide sur les modalités formulaire, image et document PDF/TXT.
3. **Sur-escalade prudente sur chocs d'angle :** comme observé sur le cas `CLM-HLD-013`, un choc touchant deux zones adjacentes (ex. pare-chocs avant et aile avant gauche) déclenche par prudence une revue humaine pour discordance de zone.
4. **Artefact du jeu synthétique `CLM-SYN-004` :** le cas de départ réutilise `repair-estimate.txt` (1 850 EUR, 2026-11-18) pour une panne mécanique déclarée à 3 100 EUR le 2026-11-28. Le moteur applique une pondération réduite (facteur d'exposition `0.20`) sur les sinistres exclus au titre de `C-02` (exposition financière nulle) afin d'éviter un faux positif de fraude tout en conservant une trace d'audit.
