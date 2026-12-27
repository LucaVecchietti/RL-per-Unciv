# File 29 — Decisioni di governo (Tappe E e F)

Ambito `govern` (`GovernEncoder` in Python, `RlDiplomacy.kt` nel motore). Tipi di decisione:

| Tipo | Quando | Opzioni |
|---|---|---|
| `diplo` | ogni turno, per ogni rivale conosciuto, fino a 4 proposte | niente, dichiarare o preparare guerra, pace, amicizia, denuncia, ambasciata, frontiere aperte, accordo di ricerca, patto difensivo, scambio di lussi, chiedere aiuto, unirsi a una guerra, guerra insieme |
| `answer` | offerte e pretese ricevute | rifiutare, accettare, controfferta (calcolata dal motore) |
| `vote` | voto per la vittoria diplomatica | astenersi, ogni rivale |
| `belief` | credenze religiose | tutte quelle disponibili |
| `greatperson` | grande personaggio gratuito | tutti quelli disponibili |
| `space` | risorse mancanti per l'astronave | tenere, liberare sciogliendo un'unità o vendendo un edificio |

## Come si sa cosa farebbe l'AI integrata
Ogni proposta dell'automazione passa da `RlDiplomacy.propose`. Con l'agente le sue routine girano a vuoto e le proposte vengono
solo raccolte; poi l'agente sceglie tra tutte quelle legali. **Il primo numero di ogni opzione dice se è ciò che farebbe
l'automazione**: è un suggerimento, come per i civili nel File 28. L'imitazione quindi è quasi automatica; una strategia
propria può venire solo dall'RL.

## Restano al motore
- Contenuto delle controfferte e quantità di oro nelle proposte di pace e ambasciata; quale unità o edificio sacrificare per l'astronave.
- Paracadute, regali di unità, coordinamento delle scorte (File 28).
- Città-stato, barbari e spie: **spenti nelle partite attuali**. Attivarli cambia le partite e quindi tutti i riferimenti.

## Difetto corretto
Fuori dal proprio turno la nostra civiltà risulta "umana": i grandi personaggi gratuiti ottenuti in quel momento (per esempio
da una meraviglia completata) non venivano mai scelti. Ora sì, anche quando gioca il maestro: i risultati precedenti
non sono confrontabili alla pari con quelli del motore nuovo.
