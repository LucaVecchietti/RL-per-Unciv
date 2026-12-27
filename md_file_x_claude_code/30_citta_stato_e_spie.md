# File 30 — Partita completa: città-stato, barbari e spie

`decision.scenarios.minor_powers: true` attiva insieme città-stato (numero per dimensione della mappa), barbari e spie. Nel protocollo
è un numero in coda al comando `play`; senza, le partite restano quelle di prima. **Cambia le partite: i riferimenti vanno rimisurati.**

Ambito `minor` (`MinorEncoder` in Python, `RlMinor.kt` nel motore), separato da `govern` perché le reti già addestrate restino valide:

| Tipo | Quando | Opzioni |
|---|---|---|
| `citystate` | ogni turno, per ogni città-stato conosciuta, fino a 4 azioni | niente, proteggere, smettere, donare 250/500/1000 oro (un dono per turno), tributo in oro o lavoratore, matrimonio (Austria), guerra, preparare guerra, pace |
| `spy` | ogni turno, per ogni spia non in viaggio | restare, andare in una qualsiasi città consentita |
| `coup` | spia pronta in una città-stato non alleata | niente, colpo di stato |

- Il primo numero di ogni opzione è il suggerimento dell'automazione, come nel File 29.
- L'agente può spostare anche una spia che sta lavorando; l'automazione sposta solo quelle libere.
- Con `govern` ma senza `minor`, guerra e pace con le città-stato restano all'automazione.
- **Barbari**: nessuna decisione nuova. Le unità li vedono come nemici e lo scopo "accampamento" esisteva già; ora contano anche
  tra le unità nemiche vicine a una città.

## Restano al motore
Donare unità a una città-stato e migliorare le sue caselle; scegliere quali missioni delle città-stato perseguire
(l'agente ne vede solo il numero).
