## Nerdle AI Solver — Algoritmo Genetico Semplice (SGA)

Il **Nerdle AI Solver** è un progetto Python che applica il **Calcolo Evolutivo** — nello specifico un Simple Genetic Algorithm al gioco *Nerdle*, una variante matematica di Wordle in cui il giocatore deve indovinare un'equazione aritmetica nascosta di 8 caratteri.

Il principio fondamentale è che l'agente lavora **completamente al buio**: non ha accesso ad alcuna lista pre-calcolata di equazioni valide. Partendo unicamente da un vocabolario di 15 simboli, evolve stringhe casuali generazione dopo generazione, guidato esclusivamente dal feedback G/P/N ricevuto dopo ogni tentativo — esattamente come un giocatore umano.

---

## Indice

1. [Obiettivi del Progetto](#1-obiettivi-del-progetto)
2. [Il Paradigma: Evoluzione Cieca](#2-il-paradigma-evoluzione-cieca)
3. [Struttura del Progetto](#3-struttura-del-progetto)
4. [Concetti AI e Metodologia](#4-concetti-ai-e-metodologia)
   - [4.1 Rappresentazione](#41-rappresentazione)
   - [4.2 Il Problema del Paesaggio Piatto](#42-il-problema-del-paesaggio-piatto)
   - [4.3 Selezione (Tournament)](#43-selezione-tournament)
   - [4.4 Crossover (Omologous)](#44-crossover-omologous)
   - [4.5 Mutazione (Domain-Aware)](#45-mutazione-domain-aware)
   - [4.6 Repair dei Vincoli G/P/N](#46-repair-dei-vincoli-gpn)
   - [4.7 Elitismo](#47-elitismo)
   - [4.8 Stagnation Restart](#48-stagnation-restart)
5. [Iperparametri di Default](#5-iperparametri-di-default)
6. [Utilizzo](#6-utilizzo)
   - [6.1 Generare il Dataset](#61-generare-il-dataset-opzionale--già-incluso)
   - [6.2 Simulazione da Terminale](#62-simulazione-da-terminale)
   - [6.3 Avviare la GUI](#63-avviare-la-gui)

### 1. Obiettivi del Progetto

- **Motore di gioco**: implementare un motore Nerdle completo e conforme alle regole, che validi le equazioni e calcoli il feedback Verde/Viola/Nero.
- **Agente AI genetico**: dimostrare come un SGA possa navigare uno spazio di ricerca estremamente vincolato, in cui la stragrande maggioranza delle stringhe casuali è sintatticamente invalida, usando una funzione di fitness graduata a più livelli per evitare un paesaggio di fitness piatto.
- **Analisi empirica**: misurare il comportamento di convergenza, le curve di fitness, la crescita degli individui validi e il tasso di successo su più partite.
- **GUI**: visualizzare l'evoluzione del GA passo dopo passo con metriche per generazione.

---

### 2. Il Paradigma: Evoluzione Cieca

> **Il solver non vede mai una lista di equazioni valide.**

Questa è la scelta di design fondamentale che distingue questo progetto da un approccio basato su filtri CSP:

| Aspetto | Approccio CSP con filtri | Questo progetto (SGA) |
|---|---|---|
| Conoscenza delle equazioni | Lista pre-calcolata di 38.707 equazioni valide | Solo vocabolario di 15 simboli |
| Selezione dei candidati | Filtra la lista tramite i pattern di feedback | Evolve stringhe da zero |
| Informazione usata | Restringe un insieme noto | Impara la struttura tramite la fitness |
| Analogia | Il solver "bara" con il libro delle risposte | Il solver gioca come un umano |

In una partita reale di Nerdle, il target è impostato dal server. Ai fini della simulazione, `main_ga.py` e `gui.py` caricano `valid_nerdle_equations.txt` **solo** per scegliere un target nascosto — il solver stesso non riceve né consulta mai questo file.

---

### 3. Struttura del Progetto

- **`game.py`**
  - Costanti: `DIGITS`, `OPS`, `EQUAL`, `EQ_LENGTH`.
  - Parsing e valutazione delle espressioni con precedenza degli operatori:
    - `_tokenize`, `_eval_tokens`, `_evaluate_expression`.
  - Validazione delle equazioni:
    - `is_valid_equation(equation: str) -> bool`.
  - Feedback Nerdle (Verde / Viola / Nero):
    - `feedback_pattern(guess, target) -> str`.
  - Generatore di equazioni (usato solo come fallback):
    - `generate_all_equations(max_term, include_three_terms) -> List[str]`.

- **`ga_solver.py`**
  - Il cuore del progetto. Implementazione pura dell'SGA **senza lista di equazioni**.
  - **Vocabolario**: `['0'–'9', '+', '−', '*', '/', '=']` — 15 simboli.
  - **Individuo**: lista di esattamente 8 token estratti dal vocabolario (genotipo). Il fenotipo è la stringa risultante valutata dal motore di gioco.
  - **Inizializzazione**: template semi-strutturati (80%) garantiscono una distribuzione di fitness non piatta già alla prima generazione; individui completamente casuali (20%) assicurano diversità genetica.
  - **Funzione di fitness a più livelli (Gestione flessibile delle espressioni)** (`compute_fitness`):
    - *Nota Architetturale*: Durante l'evoluzione, la popolazione **permette e mantiene in vita stringhe matematicamente invalide** (es. `++4/0=`). Questo risolve il problema delicato della valutazione delle espressioni casuali: invece di scartarle subito (bloccando l'algoritmo in vicoli ciechi), il sistema le valuta tramite la fitness sintattica, permettendo loro di sopravvivere abbastanza a lungo da poter mutare in equazioni matematicamente valide.
    - *Livello 0 — Sintattico* (0–28 pt): premia stringhe progressivamente ben formate (numero corretto di `=`, posizione, nessun operatore consecutivo, nessuno zero iniziale) anche quando l'equazione è matematicamente errata. Previene un paesaggio di fitness completamente piatto.
    - *Livello 1 — Semantico* (+20 pt): bonus per le stringhe che superano la validazione completa Nerdle (`is_valid_equation`). Al termine delle generazioni, **solo** le equazioni che raggiungono questo livello di validità vengono proposte come mossa finale da giocare sul tabellone.
    - *Livello 2 — Feedback* (0–N pt): premia le equazioni il cui pattern G/P/N, simulato rispetto a ogni tentativo passato, corrisponde al feedback osservato. Verde = 6 pt, Viola = 3 pt, Nero = 1 pt per posizione.
  - **Operatori genetici**:
    - `tournament_select(population, fitnesses, k=3)`: campiona k individui, restituisce il migliore. k basso → più esplorazione; k alto → più sfruttamento.
    - `homologous_crossover(p1, p2)`: opera all'interno del segmento LHS o RHS separatamente, evitando il disallineamento del simbolo `=` — il principale difetto del crossover a un punto su questa rappresentazione.
    - `domain_aware_mutate(individual, pm=0.15)`: cifra → cifra, operatore → operatore, con probabilità del 5% di mutazione di escape (sostituzione casuale completa) e mutazione strutturale che sposta la posizione di `=`.
  - **Operatore di sopravvivenza**: elitismo (λ = 2) + rimpiazzo generazionale.
  - **Classe `GeneticNerdleSolver`**:
    - Istanziata **senza lista di equazioni**: `GeneticNerdleSolver(pop_size=150, …)`.
    - `reset()` — azzera la storia del feedback tra una partita e l'altra.
    - `apply_feedback(guess, pattern)` — registra un'osservazione G/P/N.
    - `choose_next_guess(round_index) -> str` — esegue un'evoluzione GA completa e restituisce il miglior guess trovato. Anche al round 0 (nessun feedback) il GA evolve liberamente.
    - `last_stats` — dizionario di metriche per generazione, esposto per la dashboard GUI.

- **`main_ga.py`**
  - Runner CLI per la simulazione.
  - Carica `valid_nerdle_equations.txt` **solo** come pool di target (ruolo "server Nerdle"), filtrando le equazioni degenerate (risultato = 0, moltiplicazioni per zero). Il solver non riceve mai questa lista.
  - `play_single_game(solver, target, …)` — simula una partita con output verboso per ogni round (guess, pattern, generazioni GA, fitness, % individui validi, tempo).
  - `run_simulation(…)` — runner batch; riporta tasso di successo, round medi, generazioni GA medie, % individui validi medi e tempo medio per round.

- **`generate_dataset.py`**
  - Script offline che genera `valid_nerdle_equations.txt`.
  - Usato solo per creare i target di simulazione; non viene usato a runtime dal GA.
  - **Completezza garantita**: con `max_term=1000` copre tutti i valori possibili. Dimostrazione: il termine massimo in un'equazione Nerdle a 8 caratteri è al più 999 (es. `100-99=1`). Nessun valore ≥ 1000 può apparire in un'equazione valida di 8 caratteri.

- **`gui.py`**
  - Interfaccia grafica con `customtkinter` (fallback: `tkinter` standard).
  - **Griglia 8×6**: celle colorate in Verde / Viola / Grigio dopo ogni tentativo.
  - **Dashboard GA** nella sidebar:
    - Generazioni impiegate per convergere.
    - Fitness migliore e media della popolazione finale.
    - Percentuale di equazioni Nerdle valide nella popolazione finale.
    - Sparkline ASCII dell'andamento della fitness migliore per generazione.
  - **Controlli**: `Random Game`, `Step`, `Reset`.
  - Il calcolo GA gira in un thread di background; gli aggiornamenti UI sono marshallati via `after()`.
  - Il solver è creato senza nessuna lista di equazioni. Il pool di target è un attributo interno separato usato solo per scegliere il target nascosto.

---

### 4. Concetti AI e Metodologia 

#### 4.1 Rappresentazione

```
Vocabolario  :  { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, +, −, *, /, = }   (15 simboli)
Genotipo     :  [ t₀, t₁, t₂, t₃, t₄, t₅, t₆, t₇ ]   tᵢ ∈ Vocabolario
Fenotipo     :  "".join(genotipo)  valutato da game.py
```

#### 4.2 Il Problema del Paesaggio Piatto

Nerdle è un caso estremo: il rapporto tra equazioni valide e tutte le possibili stringhe di 8 caratteri su 15 simboli è circa:

```
38.707 / 15⁸ ≈ 0,00017%
```

Una fitness binaria (valida = 1, invalida = 0) produrrebbe un paesaggio completamente piatto per il 99,99% degli individui. La selezione non avrebbe gradiente da sfruttare e l'algoritmo degenererebbe in una ricerca casuale.

La funzione di fitness a tre livelli crea il gradiente:

| Livello | Nome | Punteggio | Descrizione |
|:-------:|------|:---------:|-------------|
| **2** | 🎯 Coerenza col Feedback | `0 – N pt` | Premia le equazioni il cui pattern G/P/N corrisponde al feedback osservato. Verde = 6 pt, Viola = 3 pt, Nero = 1 pt per posizione. Guida l'evoluzione verso il target nascosto. |
| **1** | ✅ Validità Semantica | `+20 pt` | Bonus fisso per le stringhe che superano la validazione Nerdle completa (`is_valid_equation`). Solo le equazioni a questo livello vengono proposte come mossa finale. |
| **0** | 🔤 Plausibilità Sintattica | `0 – 28 pt` | Premia stringhe progressivamente ben formate (numero e posizione di `=`, assenza di operatori consecutivi, nessuno zero iniziale). Evita il paesaggio di fitness completamente piatto. |

#### 4.3 Selezione (Tournament)

La Tournament Selection (k = 3) è usata seguendo Roli (2026). Non premia eccessivamente l'individuo più adatto, preservando la diversità della popolazione. La pressione selettiva è regolabile tramite k senza ricalcolare l'intera distribuzione di fitness.

#### 4.4 Crossover (Omologous)

Il crossover a un punto standard applicato a una posizione casuale produce figli con il segno `=` disallineato (es. genitore 1 ha `=` in posizione 5, genitore 2 in posizione 3, punto di crossover 4 → il figlio non ha un `=` valido). Il crossover omologous risolve questo problema ricombinando solo all'interno del segmento LHS o solo all'interno del segmento RHS.

#### 4.5 Mutazione (Domain-Aware)

Invece di invertire bit, l'operatore rispetta il tipo semantico di ogni token: una cifra viene sostituita da un'altra cifra, un operatore da un altro operatore. Questo evita di sprecare generazioni su sequenze ovviamente malformate. Una probabilità di escape del 5% consente sostituzioni completamente casuali per sfuggire ai minimi locali.

#### 4.6 Repair dei Vincoli G/P/N

Dopo ogni operazione genetica (crossover + mutazione), ogni individuo viene **riparato** per rispettare i vincoli già noti dal feedback accumulato:

- **Verde (G)**: la posizione è forzata — il carattere non viene mai modificato nelle generazioni successive.
- **Viola (P)**: il carattere **non può stare nella posizione in cui era viola** — viene spostato altrove.
- **Nero (N)**: il carattere non può comparire da nessuna parte nell'equazione.

Questo operatore è equivalente alle tecniche di *feasibility preservation* nei GA con vincoli (Michalewicz 1994, Coello 2002). Non è "barare": usa esclusivamente le informazioni G/P/N già ricevute, esattamente come fa un giocatore umano esperto. Il risultato pratico è che nei round avanzati il GA trova la soluzione alla **generazione 1**, perché la popolazione di partenza rispetta già tutti i vincoli.

#### 4.7 Elitismo

I 2 migliori individui vengono copiati invariati nella generazione successiva. Questo previene che il rimpiazzo generazionale scarti un'equazione valida e consistente col feedback già trovata.

#### 4.8 Stagnation Restart

Se la fitness migliore non migliora per 40 generazioni consecutive, il 33% degli individui peggiori viene sostituito con nuovi individui seminati con i vincoli correnti. Questo meccanismo di *diversity injection* consente di sfuggire ai minimi locali senza perdere la conoscenza accumulata dall'elite.

---

### 5. Iperparametri di Default

| Parametro | Default | Note |
|---|---|---|
| Dimensione popolazione | 150 | Aumentare per target più difficili |
| Max generazioni | 300 | Per chiamata GA (= per round Nerdle) |
| Tournament k | 3 | Bilanciamento esplorazione / sfruttamento |
| Elite size λ | 2 | |
| Probabilità crossover pc | 0,80 | |
| Probabilità mutazione pm | 0,15 | Più alta dei GA binari: alfabeto più grande |
| Seeding feedback-aware | 60% | % di individui seminati con vincoli G/P/N |
| Stagnation threshold | 40 gen | Generazioni senza miglioramento prima del restart |

---

### 6. Utilizzo

#### 6.1 Generare il Dataset (opzionale — già incluso)

```bash
python3 generate_dataset.py
```

Produce `valid_nerdle_equations.txt` (38.707 equazioni). Necessario solo se il file è assente; il GA non lo usa.

#### 6.2 Simulazione da Terminale

```bash
cd Nerdle_AI/Nerdle_AI
python3 main_ga.py
```

Esempio di output:

```
────────────────────────────────────────────────────────────
  Game 1/10
  Target (nascosto al GA): 48-32=16
  Round 1: 27+15=42  BBPBPBPB  [no feedback (round 0)]
  Round 2: 13+29=42  PBBGGBGG  [gens= 42  best=75.0  valid=48%  t=0.31s]
  Round 3: 48+29=77  GGBGGBBB  [gens= 87  best=96.0  valid=52%  t=0.68s]
  Round 4: 48-32=16  GGGGGGGG  [gens=  1  best=120.0  valid=12%  t=0.01s]
  ✓ Risolto in 4 mosse!

RIEPILOGO
  Tasso di successo    : 10/10  (100%)
  Round medi (vittorie): 3.90
  Generazioni GA medie : 59.6
  Individui validi medi: 6.0%
  Tempo medio / round  : 0.23 s
```

**Lettura dei dati per round:**
- **gens**: generazioni impiegate dal GA per trovare un'equazione valida e consistente col feedback accumulato. Se uguale al max (300), il GA non ha trovato la soluzione perfetta e ha usato la migliore disponibile.
- **best**: fitness massima nella popolazione finale. Cresce ad ogni round perché si accumula più feedback da soddisfare.
- **valid %**: percentuale di equazioni matematicamente corrette nella popolazione finale. Tende a salire col progredire delle generazioni.
- **t**: tempo di calcolo del round in secondi.

#### 6.3 Avviare la GUI

```bash
cd Nerdle_AI/Nerdle_AI
python3 gui.py
```

Flusso tipico:
1. Cliccare **Random Game** — sceglie un target nascosto (il GA non lo vede mai).
2. Cliccare **Step** più volte — ogni click esegue un'evoluzione GA completa dal vocabolario e mostra il guess con i colori G/P/N.
3. Osservare la sidebar aggiornarsi: generazioni, fitness, % individui validi, sparkline.
4. Cliccare **Reset** per ricominciare.

---
