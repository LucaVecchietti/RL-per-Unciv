# 33 — Rete madre: un voto a ogni scelta

**Decisione dell'utente (30/12/2026):** una rete che vede tutte le decisioni, dà un punteggio a ognuna e rimanda indietro quelle troppo basse.
Il voto vale per OGNI scelta, passi delle unità compresi, "anche se deve fare 100000 partite".

## Perché
- Le 8 reti vedono la stessa situazione ma non i piani delle altre.
- L'esito finale è uno solo per migliaia di decisioni: il RL con la vista è rimasto intorno al 41% di vittorie per 21 cicli.

## Come
1. **Confronti.** Salvataggio a inizio turno; da lì copie della partita in cui una sola decisione cambia, giocate avanti per alcuni turni e ripetute.
   Il motore non è deterministico: si confrontano medie di più ripetizioni, mai una copia sola.
   Le decisioni da confrontare si estraggono da tutti gli 8 ambiti, con una quota garantita per ciascuno.
2. **Rete madre.** Ingressi: situazione comune, mappa, ultime decisioni di tutte le reti, opzioni della decisione attuale.
   Uscite: un voto per ogni opzione e la stima di vittoria. Impara dai confronti (quale opzione è andata meglio) e dall'esito delle partite intere.
   I confronti coprono un campione; il voto lo dà la rete, quindi c'è per ogni scelta.
3. **Veto.** Se un'opzione ha un voto molto migliore di quella scelta, si passa a quella. La soglia sta in config e dipende da quanto il voto è affidabile in quell'ambito.
4. **Addestramento delle 8 reti** con il voto della madre al posto del solo esito finale.
5. **Piano comune** (strategia comunicata alle 8 reti): dopo, se il voto funziona.

## Controlli, prima di spendere molte partite
- Il voto indovina l'opzione migliore, su confronti di partite mai viste, più spesso del caso e della rete attuale? Misura separata per ambito.
- Quante scelte cambia il veto, e in quali ambiti (le lezioni di mappa cambiavano il 57% delle scelte di città e hanno rovinato le reti).
- 240 partite con e senza veto. Si adotta solo se è chiaramente meglio di `nuovo`.

## Tempi
Misurato il 30/12: circa 140 partite intere l'ora con 5 in parallelo, quindi 100.000 partite intere = circa 30 giorni senza pause.
I confronti sono pezzi di partita e costano meno: da misurare. Tutto deve essere riprendibile dopo un'interruzione.
