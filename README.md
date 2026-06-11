<a id="readme-top"></a>

<div align="center">

# 🎭 Puls-Events — Assistant culturel RAG

**POC d'un chatbot de recommandation d'événements culturels à Lyon, fondé sur une architecture RAG (Retrieval-Augmented Generation).**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?logo=langchain&logoColor=white)
![Mistral AI](https://img.shields.io/badge/Mistral_AI-FA520F?logo=mistralai&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-vector_store-005571)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Ragas](https://img.shields.io/badge/Ragas-eval-6A1B9A)

</div>

---

## Table des matières

- [À propos du projet](#à-propos-du-projet)
- [Construit avec](#construit-avec)
- [Architecture](#architecture)
- [Pour commencer](#pour-commencer)
- [Utilisation](#utilisation)
- [Évaluation (Ragas)](#évaluation-ragas)
- [Tests & intégration continue](#tests--intégration-continue)
- [Structure du dépôt](#structure-du-dépôt)
- [Limites & perspectives](#limites--perspectives)

---

## À propos du projet

**Puls-Events** est un assistant conversationnel qui répond aux questions du public sur les
**événements culturels publics de Lyon** (concerts, expositions, ateliers, spectacles…) en
s'appuyant **exclusivement** sur un corpus de données réelles issu d'**Open Agenda**.

**Problématique.** Un grand modèle de langage interrogé seul *hallucine* : il invente des noms
d'événements, des dates et des lieux plausibles mais faux. Pour un service de recommandation
culturelle, c'est rédhibitoire. Le pattern **RAG** répond à ce problème : on n'interroge pas le
modèle « de tête », on lui fournit en contexte les événements réellement indexés et on lui interdit
de sortir de ce contexte.

**Objectif du POC.**

- Indexer un corpus d'événements lyonnais et le rendre interrogeable en langage naturel.
- Garantir des réponses **ancrées** (grounded) et **anti-hallucination** (fallback explicite quand
  l'information n'existe pas dans le corpus).
- Exposer le système via une **API** et une **interface de démonstration**.
- **Mesurer** la qualité des réponses avec une méthodologie d'évaluation reproductible (Ragas).

**Périmètre.** Une seule ville (**Lyon**), fenêtre glissante d'**un an**, **1 574 événements**
indexés (snapshot du 29 mai 2026). Le système est **sans mémoire conversationnelle** (single-turn) —
hors périmètre du POC.

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Construit avec

| Couche | Technologie | Rôle |
|---|---|---|
| **Source de données** | API Opendatasoft v2.1 — dataset `evenements-publics-openagenda` | Événements publics (Open Agenda), filtrés sur Lyon |
| **Traitement** | pandas, pyarrow | Nettoyage, filtrage, sérialisation en Parquet |
| **Embeddings** | `mistral-embed` (via `langchain-mistralai`) | Vectorisation sémantique des événements |
| **Vector store** | FAISS (CPU) | Recherche par similarité, indexé par `uid` |
| **Reranker** | `BAAI/bge-reranker-v2-m3` (cross-encoder, via `sentence-transformers`) | Réordonne les candidats FAISS pour gagner en pertinence |
| **LLM** | `mistral-large-latest` (`ChatMistralAI`, température 0) | Génération de la réponse ancrée |
| **Orchestration** | LangChain (LCEL) | Chaîne `retriever → prompt → llm → parser` |
| **API** | FastAPI + Uvicorn | Endpoints REST, streaming SSE |
| **Interface** | Streamlit | UI de démonstration « produit », découplée de l'API |
| **Évaluation** | Ragas 0.4.x (stack « collections » + `instructor`) | Métriques de qualité (juge LLM) |
| **Conteneurisation** | Docker + Docker Compose | Stack reproductible en une commande |
| **CI** | GitHub Actions | Tests à chaque push + automatisation de l'éval |
| **Outillage** | uv, pytest, ruff, mypy | Gestion de dépendances, tests, lint, typage |

### Justification des choix techniques

| Choix | Décision | Pourquoi |
|---|---|---|
| **LLM `mistral-large-latest`, température 0** | Modèle de génération | L'écosystème Mistral est imposé par le brief ; le modèle `large` maximise la qualité des réponses ancrées. La température 0 rend la sortie **déterministe** — indispensable pour une évaluation Ragas reproductible. |
| **Embeddings `mistral-embed` via API** | Vectorisation | Cohérence avec l'écosystème Mistral et **image Docker plus légère** (pas de modèle d'embeddings local à empaqueter). Choix révisé en cours de projet par rapport à une option BGE-M3 locale. |
| **FAISS-CPU** | Vector store | Le corpus est petit (**1 574 vecteurs**) : la recherche CPU est instantanée, le GPU serait inutile. Garantit la **portabilité** (le brief recommande explicitement `faiss-cpu`). |
| **Reranker `bge-reranker-v2-m3` (cross-encoder)** | Réordonnancement | La similarité vectorielle seule classe mal certaines requêtes bruitées. Le cross-encoder re-score le pool (`fetch_k=100`) et garde le **top-5** réellement pertinent. Activable/désactivable par requête (compromis pertinence/latence). |
| **1 événement = 1 `Document` (pas de chunking)** | Granularité d'indexation | Un événement est une **unité sémantique atomique et courte** (titre, date, lieu, description). Le découper en chunks fragmenterait l'information et nuirait au retrieval. |
| **Orchestration LCEL (pas d'agent)** | Architecture LangChain | Le POC est **single-turn** (sans mémoire conversationnelle, hors périmètre) : une chaîne LCEL déclarative est plus simple, plus lisible et suffisante. |
| **Ragas plutôt qu'Exact Match** | Évaluation | Les réponses sont en langage naturel libre ; un Exact Match est inadapté. Ragas mesure la **fidélité au contexte** et la **pertinence sémantique** (cf. section [Évaluation](#évaluation-ragas)). |
| **Fusion `/health` dans `/metadata`** | API | Un seul endpoint sert à la fois de **carte d'identité du corpus** et de cible de *healthcheck* Docker — moins de surface, une seule source de vérité. |

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Architecture

Le système se découpe en **trois flux** : l'**indexation** (hors-ligne), la **requête** (temps réel)
et l'**évaluation** (CI). Le diagramme ci-dessous se rend nativement sur GitHub ; une version
vectorielle est disponible dans [`livrables/architecture.svg`](livrables/architecture.svg).

```mermaid
flowchart TB

    subgraph ING["🛠️ INDEXATION — hors-ligne · vue flux de donnees"]
        direction TB
        OA(["API Open Agenda"]) -->|"fetch.py : requete filtree (Lyon, < 1 an)"| RAW["Evenements bruts"]
        RAW -->|"preprocess.py : nettoyage (HTML, dates, lignes invalides)"| PARQUET[("events.parquet")]
        PARQUET -->|"documents.py"| DOCS["LangChain Documents<br/>(1 evenement = 1 Document)"]
        DOCS -->|"embeddings.py : mistral-embed"| VEC["Vecteurs semantiques"]
        VEC -->|"index.py : build / refresh (par uid)"| FAISS[("Index FAISS<br/>data/index/faiss/")]
    end

    subgraph RT["⚡ REQUETE — temps reel · vue composants"]
        direction TB
        USER(["Utilisateur"]) -->|"question"| UI["Interface Streamlit"]
        UI -->|"POST /ask - /ask/stream"| API["API FastAPI<br/>/ask - /ask/stream - /rebuild - /metadata"]
        API -->|"question"| RET

        subgraph CHAIN["Chaine LCEL · chain.py"]
            direction TB
            RET["Retriever FAISS<br/>recherche semantique<br/>fetch_k = 100 candidats"] -->|"filtre dates futures"| RR["Reranker<br/>bge-reranker-v2-m3"]
            RR -->|"top-k = 5 documents"| ASM["Assemblage du prompt<br/>prompts.py"]
            SYS["📜 Prompt systeme ancre<br/>8 consignes anti-hallucination<br/>+ exemples few-shot + fallback"] --> ASM
            ASM -->|"prompt complet<br/>(systeme + contexte top-5 + date + question)"| LLM["ChatMistralAI<br/>mistral-large-latest (temp = 0)"]
        end

        LLM -->|"reponse ancree + source"| API
        API -->|"JSON {answer, elapsed_ms}"| UI
        UI -->|"affichage"| USER
    end

    subgraph EVAL["📊 EVALUATION — CI · vue flux de donnees"]
        direction TB
        GOLD[("Golden set annote<br/>15 Q/A")] -->|"evaluate_rag.py : Ragas (juge LLM)"| SCORES["Scores Ragas<br/>faithfulness / answer_relevancy<br/>context_precision / recall"]
        FIXC[("Corpus gele<br/>eval/fixtures/")] -->|"contexte gele"| SCORES
        SCORES -->|"gate >= 0.7"| CIRES["Statut CI<br/>GitHub Actions : pass / fail"]
    end

    FAISS -.->|"charge au demarrage (lifespan)"| RET

    %% ---------- Styles ----------
    classDef actor fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#0D47A1;
    classDef store fill:#FFF3E0,stroke:#E65100,stroke-width:2px,color:#E65100;
    classDef data fill:#F1F8E9,stroke:#558B2F,stroke-width:1.5px,color:#33691E;
    classDef comp fill:#EDE7F6,stroke:#4527A0,stroke-width:2px,color:#311B92;
    classDef model fill:#E0F7FA,stroke:#00838F,stroke-width:1.5px,color:#006064;
    classDef prompt fill:#FCE4EC,stroke:#C2185B,stroke-width:2.5px,color:#880E4F;
    classDef eval fill:#F3E5F5,stroke:#6A1B9A,stroke-width:1.5px,color:#4A148C;

    class OA,USER actor;
    class PARQUET,FAISS,GOLD,FIXC store;
    class RAW,DOCS,VEC data;
    class UI,API comp;
    class RET,RR,ASM,LLM model;
    class SYS prompt;
    class SCORES,CIRES eval;

    style ING fill:#FAFAFA,stroke:#9E9E9E,stroke-width:1px,color:#424242
    style RT fill:#F5F5FF,stroke:#9E9E9E,stroke-width:1px,color:#424242
    style EVAL fill:#FAFAFA,stroke:#9E9E9E,stroke-width:1px,color:#424242
    style CHAIN fill:#FFFFFF,stroke:#00838F,stroke-width:1.5px,stroke-dasharray:4 3,color:#006064
```

### Rôle des composants clés

- **`src/data/fetch.py`** — pagine l'API Opendatasoft (100 enregistrements/appel) avec une requête
  **filtrée à la source** (`where` : Lyon, fenêtre glissante d'un an) et consolide le payload brut.
- **`src/data/preprocess.py`** — aplatit les enregistrements, nettoie le HTML, normalise les dates
  et écarte les lignes inexploitables (sans description ou sans date) →
  `events.parquet` (1 574 lignes × 57 colonnes).
- **`src/rag/documents.py`** — transforme **1 événement en 1 `Document`** : le texte embarqué
  (`page_content`) est lisible (titre, date en français, lieu, description…) ; les métadonnées
  portent les `*_ts` (timestamps epoch pour le filtrage temporel) et l'URL canonique **validée**
  (seuls les hôtes `openagenda.com` sont acceptés).
- **`src/rag/embeddings.py`** — encode chaque `Document` avec `mistral-embed` en un vecteur de
  **1 024 dimensions**, stocké dans un index FAISS `IndexFlatL2` (recherche L2 exacte, adaptée aux
  1 574 vecteurs du corpus).
- **`src/rag/index.py`** — construit / rafraîchit l'index FAISS, en utilisant l'`uid` Open Agenda
  comme identifiant FAISS (permet le refresh incrémental par `uid` : ajout / mise à jour / suppression).
- **`src/rag/chain.py`** — la chaîne LCEL. Le retriever sur-échantillonne (`fetch_k=100`), applique
  un **filtre « événements futurs »** (`lastdate_end_ts >= now`), puis le **reranker** garde le
  **top-5** qui alimente le prompt.
- **`src/rag/prompts.py`** — le prompt système **ancré** : 8 consignes anti-hallucination, exemples
  few-shot qui figent le format et la **phrase de fallback** exacte quand aucun événement ne correspond.
- **`src/api/`** — FastAPI. Les ressources lourdes (embeddings, index, LLM, reranker, chaîne) sont
  chargées **une fois au démarrage** (`lifespan`) et stockées sur `app.state`.
- **`src/ui/`** — Streamlit. **Ne dépend jamais de la chaîne RAG** : il parle à l'API en HTTP, ce
  qui prouve le découplage en démo.

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Pour commencer

### Prérequis

- **Python 3.12** et **[uv](https://docs.astral.sh/uv/)**
- Une **clé API Mistral** (gratuite sur [console.mistral.ai](https://console.mistral.ai))
- **Docker Desktop** (optionnel — uniquement pour la stack conteneurisée)

### Installation

```powershell
# 1. Cloner le dépôt
git clone <url-du-depot> ; cd OC_P9

# 2. Installer les dépendances (recrée l'environnement depuis uv.lock)
uv sync

# 3. Configurer les variables d'environnement
Copy-Item .env.example .env
# puis éditer .env et renseigner au minimum MISTRAL_API_KEY
```

Variables d'environnement (`.env`) :

| Variable | Obligatoire | Rôle |
|---|---|---|
| `MISTRAL_API_KEY` | ✅ | Clé d'accès à l'API Mistral (embeddings + LLM) |
| `ADMIN_API_KEY` | ⚠️ | Protège l'endpoint `/rebuild` (header `X-API-Key`) |
| `MISTRAL_TEMPERATURE` | — | Température du LLM (défaut `0.0`, pour la reproductibilité) |

### Construire les données et l'index

> Le dossier `data/` n'est **pas versionné** (cf. `.gitignore`). Après un clone, il faut construire
> le dataset puis l'index FAISS.

```powershell
# 1. Récupérer + nettoyer le corpus depuis Open Agenda → data/processed/events.parquet
uv run python scripts/build_dataset.py

# 2. Construire l'index FAISS → data/index/faiss/  (appelle l'API embeddings Mistral)
uv run python scripts/build_index.py
```

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Utilisation

### Lancer l'API (local)

```powershell
uv run uvicorn src.api.main:app --reload
# Swagger interactif : http://localhost:8000/docs
```

### Lancer l'interface Streamlit (local)

```powershell
uv run streamlit run src/ui/app.py
# UI : http://localhost:8501  (vise http://localhost:8000 par défaut)
```

### Lancer la stack complète avec Docker

Deux services (`api` + `ui`) démarrent avec **une seule commande**. Le `.env` est lu au runtime
(la clé n'est **jamais** inscrite dans l'image) ; `data/` est monté en bind-mount et le modèle de
reranking (~2,3 Go) est mis en cache dans un volume persistant.

```powershell
.\scripts\docker_build.ps1     # docker compose build  (première fois ou après modif de code)
.\scripts\docker_run.ps1       # docker compose up      (API :8000 + UI :8501)
```

> Au premier lancement, le reranker se télécharge dans le volume `hf_cache` ; il est réutilisé
> ensuite (pas de re-téléchargement).

### Endpoints de l'API

| Méthode | Endpoint | Description |
|---|---|---|
| `POST` | `/ask` | Répond à une question en un bloc → `{ answer, elapsed_ms }` |
| `POST` | `/ask/stream` | Répond en streaming token par token (Server-Sent Events) |
| `POST` | `/rebuild` | Reconstruit / rafraîchit l'index (⚠️ **admin**, header `X-API-Key`) |
| `GET`  | `/metadata` | Carte d'identité du corpus + config active (sert aussi de *healthcheck*) |
| `GET`  | `/docs` | Documentation Swagger interactive |

Le corps de `/ask` et `/ask/stream` accepte un **toggle reranker par requête** : `use_reranker`
(défaut `true`). Désactivé (`false`), la réponse est plus rapide (FAISS seul, sans le scoring
cross-encoder sur CPU) ; l'interface Streamlit expose ce choix via un interrupteur dans la barre
latérale.

**Exemple — cURL :**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Que faire pour la Fête de la Musique à Lyon le 21 juin 2026 ?", "use_reranker": true}'
```

**Exemple — Python :**

```python
import httpx

resp = httpx.post(
    "http://localhost:8000/ask",
    json={"question": "Un spectacle de danse le soir du 21 juin à Lyon ?"},
    timeout=60.0,
)
print(resp.json()["answer"])
```

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Évaluation (Ragas)

La qualité des réponses est mesurée avec **Ragas** sur un **golden set annoté** de **15 questions/réponses**
([`eval/golden_set.json`](eval/golden_set.json)), couvrant des cas *in-corpus*, *hors-corpus* (test de
non-hallucination) et des cas limites (questions courtes, ambiguës, accessibilité, temporelles).

L'évaluation s'exécute contre un **corpus gelé** ([`eval/fixtures/`](eval/fixtures/)) pour que le
contexte reste aligné avec les réponses annotées (pas de re-fetch ni de ré-embedding) :

```powershell
uv run python scripts/evaluate_rag.py            # run complet (15 questions, reranker actif)
uv run python scripts/evaluate_rag.py --limit 2  # validation rapide du pipeline
```

Le script génère un rapport daté dans [`eval/reports/`](eval/reports/) (JSON + Markdown) et **sort en
code non-nul** si le *gate* est franchi — ce qui fait échouer la CI sur une régression de qualité.

**Pourquoi Ragas plutôt qu'un Exact Match ?** Les réponses sont en langage naturel libre ; un Exact
Match est inadapté. Ragas évalue la **fidélité au contexte** (faithfulness) et la **pertinence
sémantique** (answer relevancy) via un juge LLM, ce qui correspond bien à la nature de la tâche.

**Méthodologie du *gate*.** Le gate est calculé sur les **questions in-corpus uniquement** : les
réponses de fallback (hors-corpus) font mécaniquement chuter l'answer relevancy et fausseraient une
moyenne globale. Seuils : `faithfulness` et `answer_relevancy` **≥ 0,70**.

**Résultats (snapshot du 29/05/2026 — in-corpus) :**

| Métrique gated | Score in-corpus | Seuil | Statut |
|---|---|---|---|
| `faithfulness` | **1,000** | 0,70 | ✅ |
| `answer_relevancy` | **0,912** | 0,70 | ✅ |

> Le juge est `mistral-small-2506` (meilleures limites free-tier) ; les réponses sont générées par le
> modèle de production `mistral-large-latest`. Les métriques de contexte (`context_precision`,
> `context_recall`) sont reportées à titre indicatif (non gated). Détails par catégorie dans
> [`eval/reports/2026-05-29.md`](eval/reports/2026-05-29.md).

### Analyse qualitative (par catégorie)

| Catégorie | faithfulness | answer_relevancy | Lecture |
|---|---|---|---|
| `in_corpus` | 1,000 | 0,912 | Réponses **ancrées** : événements réels, dates/lieux corrects, sources citées. |
| `edge_accessibility` | 1,000 | 0,965 | Robuste sur les questions d'accessibilité. |
| `edge_ambiguous` | 1,000 | 0,812 | Gère bien les formulations ambiguës. |
| `edge_short` | 0,857 | 0,786 | Tient sur les requêtes très courtes. |
| `out_of_corpus` | 0,000 | 0,000 | **Comportement voulu** : le système ne répond pas et renvoie la phrase de fallback (anti-hallucination) — il n'y a donc rien à « ancrer », d'où les zéros. |
| `temporal` | 0,375 | 0,351 | **Point faible identifié** : le raisonnement fin sur les plages de dates reste limité. |

**Lecture d'ensemble.** Sur les questions in-corpus, le système est **fidèle** (faithfulness = 1,0) :
il ne fabrique pas d'information et cite ses sources. Le score nul en *out-of-corpus* n'est **pas** un
échec mais la **preuve de l'anti-hallucination** — face à une question sans réponse dans le corpus, le
modèle refuse d'inventer et renvoie le fallback. La marge de progression principale est le
**raisonnement temporel**.

### Métriques de contexte (non gated)

| Métrique | in-corpus | Toutes questions |
|---|---|---|
| `context_precision` | 0,333 | 0,245 |
| `context_recall` | 0,819 | 0,372 |

Ces deux métriques **ne conditionnent volontairement pas le gate** — et leurs scores, en apparence
bas, sont **attendus et acceptables** ici :

- **`context_recall` (0,819 in-corpus)** est la métrique qui compte le plus pour un RAG : elle mesure
  si l'information nécessaire pour répondre est **bien présente** dans le contexte récupéré. À 0,82
  in-corpus, le retrieval ramène l'info pertinente dans la grande majorité des cas. La moyenne globale
  (0,372) est mécaniquement tirée vers le bas par `out_of_corpus` et `temporal`, où le recall vaut 0
  (aucun contexte pertinent à récupérer / échec temporel documenté plus bas).
- **`context_precision` (0,333 in-corpus)** est modérée **par conception** : on sur-échantillonne
  (`fetch_k=100` → top-5) pour donner un large pool au reranker, donc le top-5 final contient parfois
  des événements proches mais non strictement pertinents (du **bruit**). Ce bruit **n'est pas un
  problème**, et c'est le point clé : la `faithfulness` à **1,0** prouve que le LLM **ignore le bruit**
  et n'exploite que l'information réellement pertinente. Une précision basse n'aurait été grave que si
  elle s'était traduite par des hallucinations — ce qui n'est pas le cas.

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Tests & intégration continue

```powershell
uv run pytest --cov=src --cov-report=term-missing
```

La suite couvre l'ensemble du pipeline : `fetch`, `preprocess`, `documents`, `index`, `chain`, `api`
et le client `ui`. Les tests de l'API **n'effectuent aucun appel Mistral** : la chaîne, le vector
store et le LLM sont remplacés via `app.dependency_overrides`, et le `lifespan` n'est jamais déclenché.

Deux workflows **GitHub Actions** :

| Workflow | Déclencheur | Rôle |
|---|---|---|
| [`tests.yml`](.github/workflows/tests.yml) | chaque `push` / `pull_request` | Tests pytest (zéro appel Mistral, aucun secret requis) |
| [`ragas-eval.yml`](.github/workflows/ragas-eval.yml) | manuel (`workflow_dispatch`) + tags `v*` | **Preuve d'automatisation** de l'éval (échantillon réduit, sans reranker) ; nécessite le secret `MISTRAL_API_KEY` |

> L'éval Ragas exhaustive (golden set complet, reranker actif) est exécutée **en local sur GPU** : le
> runner GitHub gratuit (sans GPU, sans le reranker de 2,3 Go, soumis au free-tier Mistral)
> dépasserait le délai. Le workflow CI prouve que le mécanisme est automatisable et que le *gate*
> est bien câblé.

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Structure du dépôt

```
OC_P9/
├── .github/
│   └── workflows/       # Intégration continue (GitHub Actions)
│       ├── tests.yml        # Tests pytest à chaque push / pull request
│       └── ragas-eval.yml   # Éval Ragas (manuel + tags v*)
├── src/
│   ├── data/            # Ingestion & préparation
│   │   ├── fetch.py         # API Opendatasoft, requête filtrée (Lyon, < 1 an)
│   │   └── preprocess.py    # Aplatissement + nettoyage (HTML, dates) → Parquet
│   ├── rag/             # Cœur RAG
│   │   ├── documents.py     # DataFrame → LangChain Documents (1 event = 1 doc)
│   │   ├── embeddings.py    # Wrapper MistralAIEmbeddings (mistral-embed)
│   │   ├── index.py         # Build / load / refresh incrémental de l'index FAISS
│   │   ├── prompts.py       # Prompt système ancré + few-shot + fallback
│   │   └── chain.py         # Chaîne LCEL (retriever + reranker + prompt + LLM)
│   ├── api/             # API FastAPI
│   │   ├── main.py          # Application, lifespan (chargement des ressources)
│   │   ├── routes.py        # /ask, /ask/stream, /rebuild, /metadata
│   │   ├── schemas.py       # Modèles Pydantic (validation au boundary HTTP)
│   │   └── deps.py          # Providers d'injection de dépendances
│   └── ui/              # Interface Streamlit
│       ├── app.py           # UI de chat (streaming, toggle reranker, latence)
│       └── api_client.py    # Client HTTP de l'API (parser SSE)
├── scripts/             # Scripts exécutables
│   ├── build_dataset.py     # Construit data/processed/events.parquet
│   ├── build_index.py       # Construit/rafraîchit data/index/faiss/
│   ├── evaluate_rag.py      # Évaluation Ragas → eval/reports/
│   ├── docker_build.ps1     # docker compose build
│   └── docker_run.ps1       # docker compose up (avec checks préalables)
├── tests/               # Suite pytest (fetch, preprocess, documents, index, chain, api, ui)
├── eval/
│   ├── golden_set.json      # 15 Q/A annotées
│   ├── fixtures/            # Corpus gelé (events.parquet + index FAISS) pour l'éval
│   └── reports/             # Rapports Ragas générés (JSON + Markdown)
├── notebooks/           # Exploration & itérations (00 → 04 : dataset, smoke test
│                        # Mistral, retriever, reranker, RAG end-to-end)
├── livrables/           # Schéma d'architecture (SVG/MD), diagrammes + présentation
├── conftest.py          # Config pytest (rend la racine importable → src.*)
├── Dockerfile           # Image API (multi-stage uv → runtime slim, torch cu128)
├── Dockerfile.ui        # Image UI Streamlit (légère : streamlit + httpx)
├── compose.yml          # Stack 2 services (api :8000 + ui :8501)
├── pyproject.toml       # Dépendances (uv) + config pytest
├── uv.lock              # Versions verrouillées (reproductibilité de uv sync)
└── .env.example         # Modèle de configuration
```

> `data/` (corpus + index) n'est pas versionné — il se reconstruit avec les scripts ci-dessus.

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Limites & perspectives

**Limites observées (documentées par l'évaluation) :**

- **Raisonnement temporel** (point faible mesuré, cf. catégorie `temporal`) : le système ne fait
  **pas de filtrage structuré par date demandée**. La date n'est présente que sous forme de **texte**
  dans le `page_content` (matching sémantique flou : « 23 juin » ≈ « 24 juin » dans l'espace
  vectoriel), et le seul filtre sur les timestamps est le `future_only` (retrait du passé). Le
  **reranker atténue largement** ce problème : le cross-encoder re-score les ~100 candidats remontés
  par FAISS et affine sur la date au niveau sémantique — ce qui fonctionne bien **tant que le nombre
  d'événements de la période reste sous le seuil `fetch_k=100`**.
- **Free-tier Mistral** : limites de débit (erreurs 429) qui imposent un *backoff* lors des runs d'éval.
- **Latence du reranker sur CPU** : performant sur GPU, le cross-encoder est lent sur CPU (d'où le
  toggle par requête côté API/UI).

**Perspectives :**

- **Retrieval temporel structuré** : un `SelfQueryRetriever` (LangChain) traduirait la question en
  **filtre structuré sur les timestamps** (plage de dates) + requête sémantique, levant la limite du
  raisonnement temporel décrite ci-dessus. L'infrastructure de filtrage metadata existe déjà
  (`future_only`) ; il manque l'étape de parsing de la question vers une plage. **Hors périmètre de
  ce POC.**
- Exposer les **sources** comme champ structuré dans la réponse de l'API.
- **Monitoring Ragas en continu** (et pas seulement ponctuel).
- **Upload HTTP** du Parquet pour un `/rebuild` sans accès au système de fichiers.
- **Déploiement cloud** (au-delà de la démo locale).
- Mémoire conversationnelle (multi-turn) — explicitement hors périmètre du POC.

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

---

<div align="center">

*Projet pédagogique — parcours OpenClassrooms « Réalisez un POC » (Projet 9). Données : Open Agenda
via Opendatasoft. LLM & embeddings : Mistral AI.*

</div>
