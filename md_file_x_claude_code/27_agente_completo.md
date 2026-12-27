# File 27 — Agente completo: l'RL decide tutto

## Obiettivo (deciso dall'utente il 2026-12-24)
L'agente prende **ogni decisione di gioco**. A fine percorso l'automazione del motore non gioca più nulla
per la nostra civiltà. L'AI integrata resta come **maestro** (imitazione), come **supplente** per le parti
non ancora apprese e come **avversario**.

Traguardo misurabile: senza supplente, a Prince, percentuale di vittorie superiore a quella dell'AI integrata
che gioca al nostro posto sulle stesse mappe.

**Precisazione dell'utente (2026-12-26):** la partita intera deve funzionare su qualsiasi mappa, di qualsiasi dimensione,
con civiltà diverse. Il duello India-Roma su mappa Tiny resta il banco di prova per confrontare le tappe; addestramento
e verifica finale usano scenari vari (`decision.scenarios`: 32 civiltà, 11 tipi di mappa, da Tiny a Huge, da 1 a 11 avversari).

**Autonomia:** tra una tappa e l'altra non servono conferme.

## Perché non basta estendere l'ambiente attuale
| Problema | Oggi | Serve |
|---|---|---|
| Velocità | ogni azione rilegge e riscrive il save JSON (~80 step/s con 4 env) | partita tenuta in memoria nella JVM |
| Azioni | `Discrete(24)` fisso | lista variabile di azioni legali, fornita dal motore |
| Osservazione | 64 numeri, nessuna mappa | mappa, unità, città, tecnologie, diplomazia |
| Apprendimento | da zero, scelte casuali | prima imitazione dell'AI, poi RL |

## Architettura
### 1. Server in memoria (Kotlin)
- `open <seed> <difficoltà> <avversario>`: crea la partita e la tiene in memoria.
- `state`: osservazione + entità che deve decidere + lista delle **azioni legali**, ognuna con le sue caratteristiche.
- `act <indice>`: esegue l'azione e passa alla decisione successiva. Il turno termina con un'azione esplicita.
- `delegate <domini>`: domini ancora affidati all'automazione del motore.
- L'osservazione contiene solo ciò che la nostra civiltà può vedere (nebbia di guerra inclusa).

### 2. Rete a punteggio di azioni
Non un'uscita per ogni azione possibile: la rete assegna un punteggio a ciascuna azione legale, partendo dallo
stato e dalle caratteristiche dell'azione. Copre così qualunque edificio, unità, tecnologia o casella senza
cambiare forma. Conseguenza: serve una policy personalizzata, non la `MlpPolicy` standard.

### 3. Imitazione, poi RL
1. Il motore gioca e si registrano le coppie (stato, azione scelta dall'AI).
2. La rete impara a riprodurle: punto di partenza vicino all'AI integrata, non casuale.
3. PPO la migliora giocando, con una penalità iniziale se si allontana troppo dal maestro.

## Inventario delle decisioni e ordine di conquista
| Tappa | Dominio | Decisioni |
|---|---|---|
| A | Civiltà | tecnologia da ricercare, tecnologie gratuite, politiche |
| B | Città | produzione, acquisti con oro/fede, caselle lavorate e specialisti, annessione/fantoccio/distruzione, vendita edifici |
| C | Civili | esplorazione, fondazione città, lavoratori (miglioramenti, strade, riparazioni), scorta |
| D | Guerra | movimento, attacco, bombardamento dalle città, fortificazione, cura, saccheggio, promozioni, potenziamenti, unità aeree e nucleari, scioglimento |
| E | Grandi personaggi e religione | uso dei grandi personaggi, credenze, diffusione della fede, eresie |
| F | Diplomazia | guerra, pace, scambi, amicizia, patti, richieste, città-stato, voto diplomatico |
| G | Spionaggio | spostamento e missioni delle spie |
| H | Multiplayer | giocare i turni al posto dell'utente nelle partite online (File 31) |

Città-stato, barbari e spionaggio, oggi spenti nei duelli, si attivano con le tappe F e G.

## Regola di avanzamento
Un dominio passa all'agente solo se, sulle **stesse mappe mai viste** (almeno 80), non peggiora il risultato
rispetto alla tappa precedente oltre il rumore misurato tra due serie identiche. Se peggiora: si corregge
prima di aggiungere altro. Suite dei test verde a ogni tappa.

## Tappa 0 — Fondamenta (prima di tutto il resto)
1. Attivare le condizioni di vittoria: oggi `victoryTypes` è vuoto nei duelli, si vince solo eliminando il rivale.
2. Durata delle partite adeguata a vittorie scientifiche e culturali (300 turni non bastano sempre: da misurare).
3. Server in memoria e misura della velocità, che decide quanto addestramento è realistico su questo PC.
4. Registrazione delle decisioni dell'AI per l'imitazione.
5. Riferimento: AI integrata al nostro posto, 80 mappe, con le vittorie attive.

## Rischi
- **Non è garantito** che l'agente superi l'AI integrata: ogni partita richiede migliaia di decisioni e il premio arriva alla fine.
- L'imitazione porta al livello del maestro, non oltre. Il miglioramento dipende dalla quantità di partite, quindi dalla velocità.
- Hardware attuale: 16 thread e 16 GB di RAM. Se la velocità misurata non basta, serviranno più tempo o una macchina più grande.
- Il fork del motore non è in git: tutto questo piano ci si appoggia, va versionato almeno come patch.

## Cosa resta del lavoro precedente
- `StrategicEnv`: riferimento e confronto; non è più il prodotto finale.
- Dashboard con mappa, valutazione su mappe fisse, wrapper JVM: riutilizzati.
- File 23, 25 e 26: assorbiti dalle tappe C, B e A.
