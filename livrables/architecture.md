# Architecture — POC RAG Puls-Events

Schéma d'architecture du système (source Mermaid).
À coller dans un éditeur Mermaid (mermaid.live / mermaidchart.com) puis exporter en **SVG**
pour le rapport technique et la présentation. Se rend aussi nativement dans le README GitHub.

Convention : **vue flux de données** pour l'indexation et l'évaluation (build-time),
**vue composants** pour la requête (run-time).
Légende des couleurs : acteurs externes (bleu), stockages disque (ambre), données transitoires
(vert), composants API/UI (violet), modèles ML (turquoise), prompt système (rose, mis en évidence),
évaluation (mauve).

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
