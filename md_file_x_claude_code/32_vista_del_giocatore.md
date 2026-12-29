# 32 — La vista del giocatore

Obiettivo (deciso dall'utente il 29/12/2026): le reti ricevono tutto ciò che un giocatore può vedere, anche a costo di reimparare. Mai ciò che è nascosto.

## Cosa manda il motore (`RlSight.kt`)
Con `view` tra i tipi richiesti, riga `W` prima della prima domanda di ogni turno e quando cambia una guerra:
- **mappa**: rettangolo che contiene la mappa, un byte per cella e per livello (39 livelli: esplorazione, terreno, rese, risorse, territori, città, truppe e civili, divisi tra nostri, in guerra, in pace, città-stato, barbari). Casella mai vista = tutto zero; truppe solo se visibili adesso; miglioramenti fuori vista = quelli ricordati;
- **rivali**: una scheda per ogni civiltà conosciuta (27 numeri: classifiche, città note, distanza e direzione, rapporti, altre guerre, truppe visibili vicino alle nostre città, epoca, se è umana).

Le decisioni riportano la cella propria (`at`) e quelle delle opzioni (`cells`). Livelli e numeri si aggiungono solo in coda.

## Come la usano le reti (`src/agents/sight.py`)
- `SightNet`: 4 convoluzioni sui sei vicini (dilatazioni 1, 1, 2, 4), riassunto dell'intera mappa, media e massimo delle schede dei rivali.
- Dà un contributo allo stato e uno a ogni opzione, entrambi nulli alla nascita: le scelte di partenza non cambiano.
- La mappa si elabora una volta per turno e per rete. Nel ciclo di RL ogni vista è conservata una volta per partita, compressa (1-3 KB).
- Parametri: `decision.rl.sight_channels`, `decision.rl.sight_learning_rate`.

## Limiti noti
- Nessuna memoria delle truppe viste nei turni precedenti.
- La vista è quella di inizio turno: gli spostamenti fatti durante il turno arrivano alle unità solo dai numeri delle caselle vicine.
- Tecnologie, diplomazia, città-stato e spie vedono mappa e rivali nel complesso, senza una cella di riferimento.
