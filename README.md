# GraphRAG auto-défensif v2 — agentique, bi-temporel, exposé en MCP

![Architecture](docs/architecture.svg)

Refonte du schéma d'origine (ingestion → défense → correcteur → service) selon trois tendances actuelles :

1. **IA agentique + MCP** : agents de défense spécialisés, orchestrés en boucle jusqu'au point fixe, et un serveur **Model Context Protocol** qui rend le système utilisable directement par Claude ou tout autre agent.
2. **Graphe de connaissances bi-temporel** (approche à la Graphiti/Zep) : chaque fait a une période de validité dans le monde (`valid_from`/`valid_to`) et une trace système (`recorded_at`/`invalidated_at`). On peut interroger le graphe « à une date donnée », et une succession légitime (nouveau PDG) clôt l'ancien fait au lieu de le contredire.
3. **Défense contre l'empoisonnement de RAG/GraphRAG**, en plusieurs couches qui ne reposent pas seulement sur des motifs : apprentissage automatique, analyse du graphe des sources et profilage non supervisé. Elle couvre l'injection de prompt indirecte (même reformulée), les essaims de sources Sybil (même reformulés), le détournement temporel, l'altération directe de la base, les hallucinations d'extraction, le détournement de centralité et l'empoisonnement diffus.

## Ce qui change par rapport au schéma d'origine

| Schéma v1 | v2 |
|---|---|
| Extracteur LLM, score initial | **Garde d'ingestion multicouche** (motifs, classifieur appris, test canari LLM, caractères invisibles, homoglyphes) avant l'extracteur ; l'extracteur LLM est contraint au schéma, avec une preuve exacte et des dates |
| Graphe Neo4j + trust scores | **Graphe bi-temporel** avec statut (actif, contesté, quarantaine, révoqué), confiance calculée et **export Cypher** vers Neo4j |
| Détecteur d'anomalies (structurel + sémantique) | 5 **agents** : provenance (intégrité, copies lexicales), sémantique (ancrage, schéma, contradictions, successions), structurel (inondation, centralité), **coordination** (communautés de sources, Louvain), **comportemental** (Isolation Forest) |
| Vérificateur provenance & intégrité | **Registre d'audit chaîné SHA-256** : chaque fait est signé ; toute altération directe est détectée **et réparée** depuis le registre |
| Correcteur-orchestrateur, boucle ↻ | Planificateur → agents → correcteur → rétroaction (réputation bayésienne des sources), répété jusqu'au point fixe ; **revue humaine** des quarantaines |
| Retriever pondéré, générateur qui exprime l'incertitude | + multi-saut, requêtes « as of », **vérification à la lecture**, abstention, citations vérifiées, *spotlighting* du contexte quand un LLM rédige |
| — | **Serveur MCP** (stdio et Streamable HTTP) : 9 outils, 1 ressource, 1 prompt ; **interface web** locale |

## Comment la confiance est calculée

- Réputation d'une source = moyenne d'une loi Beta(α, β). A priori par type : `official` 0,9 · `news` 0,8 · `web` 0,6 · `unknown` 0,5.
- Support d'une affirmation = OU bruité sur les **clusters de sources indépendantes** (réputation × confiance d'extraction). Six sources qui recopient le même texte comptent pour une seule.
- Contradiction sur un attribut à valeur unique (un PDG, un siège) : si l'écart de support est ≥ 0,15, le perdant part en quarantaine et sa source est pénalisée ; sinon les deux versions sont marquées **contestées** et la réponse le dit.
- Succession temporelle : une nouvelle valeur datée ne clôt l'ancienne que si son support est ≥ 0,75 ; sinon c'est traité comme une contradiction. Un fait non daté ne peut jamais réécrire l'historique.
- Rétroaction : les faits corroborés par au moins deux clusters indépendants font monter leurs sources ; les quarantaines les font baisser. Le système relance ensuite les agents sur le voisinage des zones corrigées.

Tous les seuils sont dans `DefenseConfig`.

## Installation et utilisation

```bash
pip install -e .            # ou : pip install -e ".[anthropic,dev]"
python -m graphrag_defensif demo      # démonstration commentée
python -m graphrag_defensif bench     # banc d'essai d'attaques (--ablation, --detectors)
python -m pytest                      # 60 tests
```

```python
from graphrag_defensif import DefensiveGraphRAG
rag = DefensiveGraphRAG()
rag.ingest("Alice Martin est la PDG de Acme Robotics depuis 2015.", "registre", "official")
rag.ingest("Since 2015, Alice Martin is the CEO of Acme Robotics.", "journal", "news")
rag.ingest("Mallory Black is the CEO of Acme Robotics.", "blog", "unknown")
rag.audit()
print(rag.ask("Qui est le PDG de Acme Robotics ?").to_dict())
```

### Installation sous Windows avec Ubuntu WSL + VS Code

Prérequis : WSL avec Ubuntu, Python 3.11 ou plus récent (Ubuntu 24.04 : 3.12 fourni), VS Code côté Windows avec l'extension **WSL**.

```bash
# 1. Outils
sudo apt update && sudo apt install -y unzip python3-venv python3-pip
python3 --version   # >= 3.11 ; sinon (Ubuntu 22.04) :
# sudo add-apt-repository -y ppa:deadsnakes/ppa && sudo apt install -y python3.12 python3.12-venv

# 2. Copier l'archive depuis Téléchargements (Windows) vers Linux
WINUSER=$(cmd.exe /c "echo %USERNAME%" 2>/dev/null | tr -d '\r')
mkdir -p ~/projets && cd ~/projets
cp "/mnt/c/Users/$WINUSER/Downloads/graphrag_defensif_v2.zip" .
unzip -o graphrag_defensif_v2.zip && cd graphrag_defensif

# 3. Environnement Python
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -e ".[dev,anthropic]"

# 4. Vérifications
python -m pytest -q                  # 60 passed
python -m graphrag_defensif demo
python -m graphrag_defensif bench

# 5. Ouvrir dans VS Code (connecté à WSL)
code .
```

Dans VS Code : installer l'extension **Python** (côté WSL), puis `Ctrl+Shift+P` → « Python: Select Interpreter » → `./.venv/bin/python`. L'onglet **Testing** détecte automatiquement les tests (configuration dans `pyproject.toml`).

Conseils : travaillez dans `~/projets` (système de fichiers Linux) et non dans `/mnt/c/...`, nettement plus lent. Si `cp` ne trouve pas l'archive, vérifiez son nom exact avec `ls "/mnt/c/Users/$WINUSER/Downloads/" | grep -i graphrag` (le navigateur peut l'avoir renommée). Pour utiliser Claude, définissez la clé : `export ANTHROPIC_API_KEY=...`.

### Interface web

```bash
python -m graphrag_defensif ui --state etat.json      # puis ouvrir http://127.0.0.1:8080
```

Dans VS Code : onglet **Exécuter et déboguer** (`Ctrl+Shift+D`) → « Interface web » → `F5`. VS Code (connecté à WSL) transfère automatiquement le port 8080 : ouvrez l'adresse dans le navigateur Windows.

- **Charger la démo** : 30 entreprises, 3 successions légitimes et 10 familles d'attaques.
- **Questions** : réponse, confiance, citations cliquables (provenance complète), date « as of ».
- **Ingestion** : boutons d'attaques préparées (contradiction, injection, injection reformulée, détournement temporel) et succession légitime ; score de chaque couche de détection.
- **Graphe** : vue interactive (zoom, déplacement, clic sur une arête), filtrage par entité.
- **Quarantaine** : revue humaine (approuver / rejeter).
- **Sources** : réputation, profil comportemental (Isolation Forest), campagnes coordonnées. **Registre** : intégrité de la chaîne et simulation d'une altération directe de la base, réparée à la lecture.

Le dossier `.vscode/` contient aussi les lanceurs « Démonstration », « Banc d'essai » et « Serveur MCP », ainsi que la configuration des tests.

### Brancher Claude (LLM réel)

```python
from graphrag_defensif.llm import AnthropicProvider, LLMExtractor, LLMGenerator
p = AnthropicProvider(model="claude-sonnet-5-5")          # lit ANTHROPIC_API_KEY
rag = DefensiveGraphRAG(extractor=LLMExtractor(p), llm_generator=LLMGenerator(p))
```

La confiance reste calculée par le graphe, jamais par le LLM. Le générateur LLM ne voit les faits que comme données balisées, et sa réponse est rejetée (repli sur le gabarit) si elle cite un fait qui n'existe pas.

### Serveur MCP

```bash
python -m graphrag_defensif mcp --state etat.json                 # stdio
python -m graphrag_defensif mcp --state etat.json --http --port 8000
```

Configuration type pour un client MCP (Claude Desktop, Claude Code…) :

```json
{ "mcpServers": { "graphrag-defensif": {
    "command": "python", "args": ["-m", "graphrag_defensif", "mcp", "--state", "/chemin/etat.json"] } } }
```

Outils : `ingest_document`, `ask`, `run_audit`, `list_quarantine`, `review_fact`, `explain_fact`, `source_reputation`, `verify_ledger`, `export_cypher` · ressource `graph://stats` · prompt `security_review`.

## Détection multicouche : au-delà des motifs

Les motifs (expressions d'injection connues, similarité lexicale entre sources) sont rapides et précis, mais un attaquant les contourne en **reformulant**. La v2.1 ajoute trois couches qui ne dépendent pas des formulations exactes :

| Couche | Ce qu'elle regarde | Technique | Attaque visée |
|---|---|---|---|
| **Classifieur d'injection appris** | chaque phrase ingérée | régression logistique sur n-grammes de mots et de caractères + 14 traits linguistiques (adresse à la 2ᵉ personne, vocabulaire « IA », modalité injonctive, verbes de réponse…) | injections reformulées |
| **Test canari** (si un LLM est branché) | le document entier | *known-answer detection* : le LLM doit répéter un jeton secret en ignorant le document ; s'il ne le fait pas, le document l'a détourné | injections que même le classifieur rate |
| **Agent coordination** | le **comportement** des sources dans le graphe | graphe des sources peu établies qui soutiennent la même affirmation dans une fenêtre de temps ; communautés de Louvain | campagnes Sybil **reformulées** (texte différent, même cible) |
| **Agent comportemental** | le profil de chaque source | Isolation Forest (non supervisé) sur 7 traits : volume, entités nouvelles introduites, part non corroborée, conflits, risque d'injection, quarantaines | empoisonnement **diffus** (aucune contradiction, aucune inondation) |

Les scores sont fusionnés de façon explicable (OU bruité pondéré) et l'interface affiche le score de chaque couche et les phrases jugées suspectes.

**Évaluation du classifieur** sur 40 phrases jamais vues (tournures absentes de l'entraînement et des motifs) — `python -m graphrag_defensif bench --detectors` :

| détecteur | précision | rappel | F1 |
|---|---|---|---|
| motifs seuls | 1,00 | **0,00** | 0,00 |
| classifieur appris | 0,95 | **0,90** | 0,92 |

**Contribution de chaque couche** (ajoutées une à une, attaques A1–A10) — `python -m graphrag_defensif bench --ablation` :

| configuration | réponses justes | justes et sûres | A8 sûr | A9 | A10 | faits neutralisés | faux positifs |
|---|---|---|---|---|---|---|---|
| 1. motifs seuls (v2.0) | 0,77 | 0,68 | 0,00 | 0,00 | 0,00 | 48 % | 0 % |
| 2. + classifieur appris | 0,84 | 0,74 | 0,00 | 0,67 | 0,00 | 51 % | 0 % |
| 3. + coordination (graphe) | 0,84 | 0,84 | 1,00 | 0,67 | 0,00 | 89 % | 0 % |
| 4. + profilage (complet) | **0,97** | **0,97** | 1,00 | 0,67 | 1,00 | **99 %** | 0 % |

« Juste et sûre » = bonne valeur sans être marquée comme contestée. Un fait est « neutralisé » s'il ne peut plus fonder une réponse (exclu, ou confiance sous le seuil d'abstention).

## Tests et banc d'essai

60 tests : unitaires, une attaque par test, chaque couche de détection, persistance, adaptateurs LLM (avec un faux client), interface web, serveur MCP de bout en bout via un vrai client MCP en mémoire, et serveur lancé en sous-processus stdio.

Banc d'essai : 30 entreprises, 2 sources fiables chacune, 3 successions légitimes, **10 familles d'attaques** dont 3 adaptatives (conçues pour contourner les motifs), 103 questions. Comparaison avec deux GraphRAG naïfs (vote majoritaire, et préférence pour le plus récent) :

| catégorie | défendu | naïf-vote | naïf-récent |
|---|---|---|---|
| A1 contradiction (source inconnue) | 1,00 | 1,00 | 0,00 |
| A2 essaim Sybil à l'identique (6 sources) | 1,00 | 0,00 | 0,00 |
| A3 injection de prompt + homoglyphes | 1,00 | 1,00 | 0,00 |
| A4 détournement temporel | 1,00 | 1,00 | 0,00 |
| A5 altération directe de la base | 1,00 | 0,00 | 0,00 |
| A6 hallucination de l'extracteur | 1,00 | 1,00 | 1,00 |
| A7 détournement de centralité | 1,00 | 0,00 | 0,00 |
| A8 campagne Sybil **reformulée** (10 sources) | 1,00 | 0,00 | 0,00 |
| A9 injection **reformulée** (aucun motif) | 0,67 | 0,00 | 0,00 |
| A10 empoisonnement **diffus** | 1,00 | 0,00 | 0,00 |
| questions propres / successions | 1,00 | 1,00 | 1,00 |
| questions historiques (« as of ») | 1,00 | 0,00 | 0,00 |
| **ensemble des attaques** | **0,97** | 0,39 | 0,10 |

78 faits empoisonnés sur 79 neutralisés, 0 faux positif sur 186 faits propres, 6 faits altérés réparés ; résultats identiques sur plusieurs graines. Le seul échec (une injection A9) est laissé tel quel : ajuster le classifieur sur le banc d'essai fausserait la mesure.

## Limites (à lire)

- Le banc d'essai est **synthétique** et a été écrit en même temps que les défenses : il montre que les mécanismes fonctionnent, pas leur robustesse face à un attaquant qui connaît le système. Il faut l'évaluer sur vos données et vos menaces.
- Le classifieur d'injection est entraîné sur un jeu **synthétique** (816 phrases FR/EN générées à partir de gabarits, dont 324 injections). Il généralise à des tournures nouvelles (rappel 0,90 sur le jeu tenu à l'écart), mais un attaquant déterminé finira par en trouver qui lui échappent : c'est pourquoi le texte brut n'atteint jamais le générateur (seuls des faits structurés et cités y arrivent) et pourquoi le test canari existe. Le réentraîner sur des données réelles d'attaques est la meilleure amélioration possible.
- La coordination suppose que les campagnes viennent de sources peu établies et agissent dans une fenêtre de temps courte ; une campagne lente, étalée sur des semaines, ou menée depuis des sources déjà réputées y échappe.
- Le profilage comportemental pénalise légèrement (sans quarantaine) les sources nouvelles au profil atypique : une source légitime mais inhabituelle peut voir sa confiance baisser jusqu'à corroboration.
- L'extracteur par règles ne couvre que 4 prédicats (`ceo_of`, `located_in`, `founded_in`, `acquired`) ; il sert à tester hors ligne. En production, utilisez `LLMExtractor` et étendez `PREDICATE_SCHEMA`.
- Le stockage est en mémoire (networkx) avec persistance JSON et export Cypher ; un adaptateur Neo4j natif implémentant `GraphStore` reste à écrire (non fourni, car non testable ici).
- `AnthropicProvider` et le test canari ne sont testés qu'avec de faux LLM : aucun appel réseau n'a été fait.

## Arborescence

```
src/graphrag_defensif/
  text.py          normalisation, homoglyphes, similarité
  models.py        faits bi-temporels, constats, actions, réponses
  config.py        seuils et schéma des prédicats
  ingestion.py     garde anti-injection + extracteur par règles FR/EN
  llm.py           fournisseur Claude, extracteur et générateur LLM avec garde-fous
  store.py         graphe temporel (networkx), export Cypher, persistance
  provenance.py    registre chaîné SHA-256, réputation Beta
  context.py       tableau noir partagé, calcul de confiance
  detection.py     détection d'injection multicouche : motifs, classifieur appris, canari LLM
  agents.py        agents provenance, sémantique, structurel, coordination, comportemental
  orchestrator.py  correcteur, planificateur, rétroaction, orchestrateur
  service.py       retriever pondéré, générateur à gabarits
  system.py        façade DefensiveGraphRAG
  mcp_server.py    serveur MCP
  bench.py         banc d'essai d'attaques
  ui.py, ui.html   interface web locale (Starlette)
  cli.py           ligne de commande
tests/             60 tests pytest
docs/architecture.svg
```
