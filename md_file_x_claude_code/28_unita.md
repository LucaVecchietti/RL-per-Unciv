# File 28 — Tappe C, D, E: le unità

Una sola decisione, `unit`, copre civili, guerra, grandi personaggi e religione: il motore ha già l'elenco delle azioni
legali di ogni unità (`UnitActions.getUnitActions`), le caselle raggiungibili e i bersagli attaccabili.

## Decisione `unit`
Per ogni unità con movimento residuo si ripete finché sceglie di fermarsi o esaurisce il movimento. Opzioni:
- `Skip`: ferma lì (con fortificazione o cura, se possibili);
- `Move` verso ogni casella raggiungibile in questo turno, scambio di posto compreso;
- `Attack` per ogni bersaglio, con danno previsto inflitto e subito;
- costruire ogni miglioramento legale sulla casella, riparare, saccheggiare;
- azioni speciali: fondare città, diffondere la religione, grandi personaggi, paracadute, preparazione dell'assedio, ecc.

La rete vede solo ciò che la nostra civiltà vede. Ogni casella è descritta da numeri (difesa, proprietario, distanza da
nemici e città, unità vicine, caselle inesplorate, rovine, valore per fondare una città, lavoro da fare): così vale per
mappe di ogni dimensione.

## Come si registra l'AI integrata
Lei non "sceglie da un elenco": agisce. Si intercetta ogni azione elementare **prima** che venga eseguita, si calcola
l'elenco delle opzioni in quel momento e si segna quale sta per fare. Punti: `UnitMovement.moveToTile` e
`swapMoveToTile`, `Battle.moveAndAttack` (i movimenti interni non contano), `Tile.startWorkingOnImprovement`,
`UnitActions.invokeUnitAction`, saccheggio, riparazione, età dell'oro, bombe atomiche e pattuglie aeree.
A fine automazione, se resta movimento, la scelta registrata è `Skip`.

Dal 26/12 la registrazione usa un'altra via (`unit` + `teach`): l'agente gioca, e per ogni scelta il motore esegue
l'automazione a vuoto fermandola prima della prima azione. Così il maestro risponde anche nelle situazioni create dalla rete.

## Scopi
Ogni opzione porta 18 indicatori: "è il primo passo verso questo scopo?". L'ordine è in `RlUnits` (soldierPurposes, poi
otherPurposes) e la dimensione in `decision_policy._PURPOSES`. Per i civili e gli aerei uno scopo coincide con la scelta
del maestro: è un suggerimento, che l'RL può imparare a non seguire.

## Decisioni collegate
- `promote`: quale promozione; `upgrade`: se potenziare un'unità e quale; `bombard`: bersaglio di ogni città.

## Costo previsto (da misurare)
Migliaia di decisioni a partita invece di centinaia. Nell'aggiornamento dell'RL si userà un campione delle decisioni,
dopo aver calcolato i vantaggi su tutta la partita.

## Rischi
- È la parte in cui imitare male costa di più: un esercito mosso male perde la partita. Regola invariata: si adotta solo se
  non peggiora oltre il rumore.
- L'AI integrata coordina più unità (assedi, scorte); la rete decide un'unità alla volta e deve ricavarlo dai numeri.
