# File 31 — Tappa H: l'agente gioca al posto dell'utente nel multiplayer

## Obiettivo (chiesto dall'utente il 2026-12-27)
Nelle partite multiplayer online l'agente gioca i turni dell'utente: scarica la partita, gioca il turno, la rimanda al server.
Si parte dopo l'esito delle verifiche sulla partita completa (File 30).

## Come funziona il multiplayer di Unciv
La partita è un file sul server (quello predefinito o uno proprio). Chi è di turno lo scarica, gioca e lo ricarica, seguito da un'anteprima.
Il motore ha già tutto: `MultiplayerServer.downloadGame`, `GameInfo.isUsersTurn`, `GameInfo.nextTurn`, `MultiplayerServer.uploadGame`.
L'agente si aggancia come nei duelli: `civ.rlDecider`, poi `TurnManager(civ).automateTurn()` (`RlSession.play`), ma per **un solo turno**.

## Differenze rispetto alle partite di addestramento
| Tema | Addestramento | Partite reali dell'utente | Conseguenza |
|---|---|---|---|
| Versione | motore 4.20.3 | Unciv 4.20.8-patch1 | portare la patch sulla versione dell'utente, in un jar separato |
| Regole | gioco base | anche con mod (Yet Another Civilization Mod: centinaia di nomi nuovi tra unità, edifici e nazioni) | le reti non conoscono quei nomi: vedi H3 |
| Avversari | solo AI | più persone, oltre alle AI | comportamento verso le persone mai addestrato né misurato |
| Durata | 500 turni, velocità Rapida (Quick), come la partita online | fino a 1500 turni, vittoria a tempo, anche velocità Epic | da provare; eventuale addestramento dedicato |
| Inizio | dal turno 0 | anche a partita avviata | l'agente eredita città ed esercito non suoi |

## Tappe
- **H1 — Versione.** Portare `engine/unciv-rl.patch` sulla 4.20.8. Fatto quando un salvataggio dell'utente si apre, gioca un turno, si salva e si
  riapre nella 4.20.8 originale. Il jar dell'addestramento non cambia finché non è verificato che i risultati restano uguali.
- **H2 — Un turno su una copia.** Comando `playturn <file in> <file out> <nazione>` nel motore e script Python `play_multiplayer.py` che carica le reti.
  Lavora solo su **copie locali**. Verifiche: cambia solo ciò che la civiltà dell'utente può cambiare, il turno passa al giocatore giusto,
  le proposte ad altre persone arrivano come offerte normali e non si ripetono a ogni turno.
- **H3 — Mod.** Prima misura: quante opzioni sconosciute alle reti compaiono per turno. Per una scelta con opzioni sconosciute decide l'AI integrata
  (supplente), così l'agente non sceglie a caso. Poi, se serve, addestramento anche con la mod attiva.
- **H4 — Server.** Scaricare e ricaricare davvero, provato prima in una **partita di prova** creata apposta. Prima dell'invio: copia di sicurezza,
  controllo che la partita sul server non sia cambiata nel frattempo e che sia ancora il turno dell'utente. In caso di dubbio non si invia nulla.
- **H5 — Uso quotidiano.** Due modi, scelti in `config/default_config.yaml`:
  - `review` (predefinito): gioca il turno, mostra un riassunto delle mosse e invia solo dopo l'ok dell'utente;
  - `auto`: controlla a intervalli se è il turno dell'utente, gioca e invia da solo. Solo per le partite elencate.
  Un turno, le mosse e lo stato si vedono nella dashboard.

## Regole di sicurezza
- Un turno inviato **non si può annullare**: nessun invio a una partita reale senza il consenso dell'utente per quella partita.
  Consenso dato il 2026-12-27 per la partita multiplayer in corso, in modo `auto`, dopo le prove su copie e la partita di prova. Non vale per altre partite.
  Gli altri giocatori sono avvisati e l'utente non pone limiti diplomatici: l'agente gioca per vincere, guerre comprese.
- Limiti diplomatici per partita (nessuno in quella in corso): civiltà a cui non dichiarare mai guerra e accordi da lasciare all'utente (alleanze con amici).
- ID utente e password del server si leggono dalle impostazioni locali di Unciv: mai in log, repository o dashboard.
- Mentre l'agente gioca un turno, l'utente non deve giocarlo in Unciv: vale l'ultimo invio e l'altro va perso.
- Gli altri giocatori dovrebbero sapere che gioca un'AI, ed essere d'accordo: decide l'utente, ma va chiarito prima di H5.

## Ordine deciso con l'utente (2026-12-27)
Verifica della partita completa → H1 → velocità Quick/Epic/Marathon, vittoria a tempo e partite fino a 1500 turni → H3 → H2 → H4 → H5 →
punti deboli (mappe grandi, dominio, difficoltà) → azioni residue.

**Nuovo vincolo (27/12):** la partita online in corso ora è salvata dalla versione **5.0.9** (compatibilità 4, come la 4.20.8). Prima di giocarci
va portata la patch anche alla versione usata dai giocatori; la 4.20.8 resta utile solo come passo intermedio.

**Versione decisa (27/12): 5.0.10-patch1 per tutti i giocatori.** Patch in `engine/unciv-rl-5.0.10.patch` (base: tag `5.0.10-patch1`), sorgenti in
`unciv/Unciv-5.0.10`, jar `unciv/Unciv-5.0.10.jar`; partite complete giocate fino alla fine. Le copie delle partite dell'utente si aprono e avanzano.

**H2, stato (27/12): fatto.** `python play_multiplayer.py partita.sav` gioca un turno su una copia. Su una copia della partita online, mod compresa: 35 turni
consecutivi senza errori, fino alla vittoria (gli altri umani passavano il turno, quindi non misura la forza). Proposte non ripetute a ogni turno: 15 in 35 turni.
Il criterio dei 50 turni non è stato raggiunto solo perché la partita è finita prima.

**H4, soluzione scelta dall'utente (27/12): agente dentro il gioco, FATTO.** `gioca_unciv.bat` avvia Unciv con il pulsante "Gioca l'agente": l'agente muove, l'utente controlla
e preme "Fine turno", l'invio lo fa il gioco. Verificato su una partita online di prova (2 turni riletti dal server). H5 è quindi "un clic per turno", non automatico.

**H4, primo tentativo: programma esterno, bloccato dal server.** Codice e controlli pronti e provati su un server locale; uncivserver.xyz (Cloudflare) permette di scaricare ma risponde 403
ai caricamenti di un programma che non è il gioco. Strade, da scegliere con l'utente: agente dentro il client Unciv, server proprio, permesso del gestore.
Prima del primo invio vero tutti i giocatori devono essere passati alla 5.0.10-patch1.

**H1 sulla 4.20.8 (passo intermedio, superato):** patch applicata al sorgente 4.20.8-patch1 in `unciv/Unciv-4.20.8` (4 conflitti risolti), salvata in
`engine/unciv-rl-4.20.8.patch` (base: tag `4.20.8-patch1`), compilata in `unciv/Unciv-4.20.8.jar`. Due partite complete giocate senza errori.
Manca la prova sui salvataggi dell'utente: serve il comando `playturn` (H2).

## Criterio di adozione
Su copie di partite reali, con e senza mod: almeno 50 turni consecutivi senza errori, e nelle partite simulate con le stesse regole
un risultato non peggiore dell'AI integrata oltre il rumore. Contro persone vere non c'è modo di misurare la forza in anticipo.
