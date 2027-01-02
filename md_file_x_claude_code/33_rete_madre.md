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
Misurato la sera del 30/12: circa 10 partite l'ora con 5 processi, cioè 1.400 confronti l'ora (33.000 al giorno).

## Prima misura: 40 partite, 5.599 confronti (30/12)
- Il voto della prima versione (impara a 30 turni, una rete sola) è al livello del caso: accordo +0,014.
- A 30 turni il metro è molto rumoroso. A 10 turni si impara di più: accordo +0,092 ± 0,017, contro +0,049 delle reti che giocano. Meglio in governo, minori, gestione, civiltà; nulla in città, acquisti, esercito, unità.
- Il voto imparato a 10 turni vale un po' anche a 30: accordo +0,041 ± 0,012.
- Seguire il voto a 10 turni non fa guadagnare: ha imparato soprattutto che l'alternativa è peggiore, non quando è migliore.
- Voto misto (10 e 30 turni, media di 5 reti), giudicato a 30: +0,46 ± 0,23 centesimi nel 10% più spinto. Debole, e scelto dopo aver provato più combinazioni: non basta.

**Conferma, regola fissata prima di vedere i dati nuovi:** voto misto, media di 5 reti, giudicato a 30 turni solo sulle partite raccolte dopo queste.
Passa se il guadagno nel 10% più spinto supera il doppio del suo errore. Solo allora si scrive il veto; altrimenti si raccoglie ancora o si cambia metro.

## Scalini (richiesta dell'utente, 30/12)
La madre prevede l'effetto di ogni scelta dopo 5, 10, 20, 30, 40 e 80 turni e il voto è la media degli scalini, ciascuno sulla propria ampiezza tipica.
- Il 30 resta per poter usare anche le 45 partite già raccolte con i soli 10 e 30.
- Solo un quarto dei salvataggi arriva a 80 turni: costa il doppio degli altri e il rumore cresce con la distanza.
- La conferma fissata sopra (misto 10 e 30) si fa comunque sulle partite nuove; il voto a scalini si giudica a parte.

## Coordinare, non solo correggere (richiesta dell'utente, 30/12)
Ogni rete gioca il proprio pezzo in modo standard: è la base. La madre deve far lavorare insieme gli ingranaggi.
Il voto da solo non basta: corregge una scelta alla volta, dopo che è stata presa. Oggi la madre vede le ultime 16 decisioni del turno, non un piano.
Il **piano comune** (punto 5) diventa quindi parte del lavoro e non un'aggiunta: la madre sceglie un indirizzo per alcuni turni (per esempio espansione, scienza, cultura, guerra a un rivale, difesa) e le 8 reti lo ricevono come ingresso.
Si misura come i voti: stesso salvataggio, piani diversi tenuti fino a 40-80 turni. Un piano muove molte scelte insieme, quindi il suo effetto dovrebbe emergere dal rumore più di quello di una scelta singola: ipotesi da verificare.

## Conferma del 31/12: 83 partite nuove, 11.630 confronti
- **Regola fissata: non passata.** Voto misto giudicato a 30 turni, 10% più spinto: +0,34 ± 0,29 centesimi, meno del doppio dell'errore. Il veto non si scrive.
- Il voto però è confermato migliore del caso e delle reti, e cresce con i dati: accordo a 10 turni +0,133 ± 0,012 (era +0,084 con 40 partite; reti +0,036), a 30 turni +0,066 ± 0,010 (era +0,036; reti +0,011).
- Va bene in civiltà, gestione, minori, governo. Ancora nulla in acquisti, esercito, città e quasi nulla nelle unità.
- Sa quando l'alternativa è peggiore (dove vota contro: -0,59 a 30 turni; dove vota a favore: -0,04), non ancora quando è migliore.

**Prossima conferma, regola fissata prima di misurare il voto a scalini:** a 300 partite, voto a scalini (6 scalini, media di 5 reti), giudicato a 30 turni solo sulle partite raccolte dopo le prime 127 (`strumenti/partite_viste_2.txt`).
Passa se il guadagno nel 10% più spinto supera il doppio del suo errore.

## Voto a scalini su 127 partite (31/12, partite mai viste a turno)
- Accordo a 5 / 10 / 20 / 30 / 40 / 80 turni: +0,17 / +0,13 / +0,08 / +0,06 / +0,06 / +0,03. Più si guarda lontano, più il caso copre l'effetto. Quello a 80 turni non si distingue dal caso.
- Nelle scelte di civiltà il 5% più spinto guadagna +4,0 ± 0,9 a 5 turni, +3,4 ± 0,7 a 10, +3,1 ± 1,1 a 30; a 40 turni non si vede più (-0,5 ± 2,1, 25 casi).
- Sono quasi tutte la stessa correzione: **prendere presto la politica Onore (Honor)** al posto di Tradizione, Libertà o dei loro rami. Nelle scelte confrontate entro il turno 120 le reti non la prendono mai.
- Attenzione: il guadagno è la vittoria stimata dalle reti, che di partite con Onore presto non ne hanno viste. Può essere una lezione vera o un errore della stima.

**Prova, regola fissata prima di vedere l'esito:** partite intere con le reti `lungo_*` e Onore preso appena disponibile entro il turno Quick 120, sulle 240 partite di `eval_lungo` (95 vinte).
Se non è peggio si estendono entrambe fino a 720 partite. Onore è utile davvero se la differenza totale supera il doppio del suo errore. Se è peggio, la stima a 30 turni inganna e il metro va cambiato.

**Esito (31/12): Onore presto è un disastro.** 15 vittorie su 240 contro 95: -33 ± 3 punti. Non è un difetto della prova: le stesse reti senza Onore, rigiocate nello stesso giorno, restano compatibili con il riferimento.
- Dopo Onore le reti ne completano tutto il ramo; nella partita seguita da vicino Tradizione arriva al turno 83 invece che al 9.
- **La stima delle reti ingannava:** +8 punti già a 5 turni per Onore entro il turno 30, a situazione identica. Le reti leggono tra i loro ingressi una politica che non conoscono. Intanto la situazione vera peggiorava (a 30 turni: crescita -35%, popolazione -12%).

## Giudice sulla situazione vera (31/12)
`src/agents/judge.py`: probabilità di vittoria imparata dagli esiti, vedendo solo classifiche mie e del rivale, turno e città. Ogni partita è giudicata da chi non ne ha visto l'esito.
- Su partite escluse prevede meglio delle reti dal turno 60 in poi (perdita 0,44 contro 0,46; dal 120 0,35 contro 0,42), poco peggio prima (0,54 contro 0,52).
- Boccia Onore entro il turno 30: -4,7 ± 2,6 a 30 turni, -11,1 ± 3,6 a 40.
- **Con questo metro il voto della madre non serve ancora a nulla** (129 partite): accordo a 30 turni +0,035 (reti +0,019), 10% più spinto -0,25 ± 0,21. Gran parte del segnale misurato prima era l'errore di stima delle reti, che la madre imparava a imitare.
- La regola per la conferma a 300 partite usava la stima delle reti: non vale più. La raccolta resta sospesa a 129 partite.

## Leve comuni (dal 31/12)
Una scelta cambiata da sola sposta la vittoria di circa 0,3 punti e si perde nel caso. Un indirizzo tenuto per tutta la partita la sposta di decine di punti: si può misurare con le vittorie vere, senza stime.
- 12 leve (espansione, scienza, cultura, esercito, crescita, oro, produzione, meraviglie, guerra, felicità, città-stato, Libertà al posto di Tradizione), ciascuna -1, 0 o +1, che spingono insieme le opzioni collegate in tutte le reti.
- La spinta è tarata per tipo di decisione: ribalta metà delle scelte di politica, il 30% di costruzioni e coloni, il 10% delle domande ripetute a ogni turno (12 partite di taratura).
- Ogni partita estrae il suo piano: ogni leva è attiva una volta su quattro. Così ogni partita informa su tutte le leve.

**Regola fissata prima di vedere l'esito:** 1.200 partite su mappe nuove (semi da 11.000.001). Per ogni leva e verso, effetto sulla vittoria con regressione e suo errore.
Le leve oltre il doppio dell'errore (al massimo le 3 migliori) formano un piano solo, provato sulle 240 partite di `eval_lungo`; se non è peggio, entrambe le prove si estendono a 720.
Il piano è utile se la differenza totale supera il doppio del suo errore. Se nessuna leva passa, il piano unico non basta e va scelto in base alla situazione.

**Esito (1/1/2027, 1.200 partite): nessuna leva passa.** Senza leve 45,8% di vittorie (48 partite); ogni leva in più peggiora in media.
- Le migliori: meraviglie +4,5 ± 3,8, produzione +4,5 ± 4,0. Le peggiori: espansione spinta -31 ± 2, frenata -21 ± 3; esercito spinto -16 ± 3; Libertà al posto di Tradizione -14 ± 3; meraviglie frenate -12 ± 4.
- Far dipendere le leve da numero di rivali, velocità e mod non prevede meglio su partite escluse (errore 0,1744 contro 0,1725). Meraviglie con almeno 4 rivali: +19 ± 6, ma è il caso migliore di 21 guardati: da riprovare, non da adottare.
- Un indirizzo fisso deciso a inizio partita non basta: le reti sono già vicine al meglio per spinte uguali dall'inizio alla fine.

**Dove si perde** (1.248 partite, versioni diverse delle reti): circa metà delle sconfitte sono eliminazioni (23% nei duelli, spesso oltre il 55% con più rivali), il resto quasi tutte vittorie scientifiche dei rivali.
Mappe Huge 15% di vittorie, Large 24%, Medium 33%, Small 40%, Tiny 53%; l'AI integrata 0, 4, 16, 19, 25%.
Prossimo passo: difesa accesa solo quando serve. Prima 120 partite registrate turno per turno (`strumenti/morti.py`) per vedere come si viene eliminati.

## Difesa solo in pericolo (1/1/2027)
120 partite registrate turno per turno: 63 vinte, 38 perse da superati, 19 da eliminati.
- Si muore quasi sempre allo stesso modo: un vicino a 4-6 caselle, circa 3 volte più forte, dichiara guerra e di solito dopo 5 turni le città cominciano a cadere. Prima del crollo di solito non c'è nessuna guerra in corso.
- **Allarme:** vicino entro 10 caselle, o nemici in guerra, con logaritmo del rapporto di forze oltre 0,7 (il doppio di noi). Acceso il 46% del tempo in chi viene eliminato, il 27% nei superati, il 16% in chi vince; suona almeno 10 turni prima nel 79% delle eliminazioni.
- Con l'allarme acceso le reti sono spinte verso truppe e mura; spento, giocano da sole. Due versioni: lieve (taratura delle leve) e forte (ribalta circa metà delle scelte di costruzione e acquisto).

**Regola fissata prima di vedere l'esito:** lieve, forte e reti da sole sulle stesse 240 mappe (semi da 11.100.001). La versione con più vittorie, se ne ha più delle reti da sole, passa alla verifica sulle 240 partite di `eval_lungo` e poi a 720.
Conta solo la verifica: la difesa è utile se la differenza supera il doppio del suo errore.

**Esito (1/1/2027): la difesa non passa.** Reti da sole 124 vittorie su 240, lieve 113 (-4,6 ± 3,7), forte 122 (-0,8 ± 3,7). Niente verifica.
- La forte riduce le eliminazioni (da 48 a 32), ma i superati salgono da 68 a 86: chi si salva è ormai indietro e perde lo stesso. Il problema nasce prima.

## Leve accese solo nell'avvio (1/1/2027)
Su 240 partite registrate, il giudice alla sola situazione del turno 100 mette in ordine vinte e perse nell'83% dei casi e spiega un terzo della differenza (fuori partita).
Le partite si possono quindi fermare al turno Quick 100: 23 secondi l'una, circa 3 volte più partite all'ora. Giocando sulle stesse mappe del controllo il caso pesa meno.
- 14 leve: le 12 comuni più lavoratori ed esploratori, spinte tarate di nuovo sui primi 100 turni (`strumenti/avvio_leve.py`).

**Regola fissata prima di vedere l'esito:** 2.400 partite (240 mappe, 10 piani a caso ciascuna). Misura: differenza di probabilità di vittoria al turno 100 dal controllo sulla stessa mappa (`strumenti/avvio_leve_esito.py`).
- Controllo del metodo: l'espansione spinta o frenata e l'esercito spinto, che nelle partite intere fanno perdere molto, devono risultare negative anche qui. Altrimenti il giudice al turno 100 inganna e le altre leve non si usano.
- Le leve oltre 2,5 volte l'errore (al massimo 3) formano un piano acceso fino al turno 100, provato su partite intere con i semi di `eval_lungo`: 240, poi 720 se non è peggio. È utile solo se la differenza totale supera il doppio del suo errore.

**Esito (1/1/2027, 2.400 partite): il metodo regge e due leve passano.** Punti di probabilità di vittoria al turno 100, a parità di mappa:
- Controllo superato: espansione spinta -25,1 ± 1,7, frenata -25,0 ± 1,5, esercito spinto -11,2 ± 1,5.
- **Meraviglie spinte +4,9 ± 1,5, esploratori frenati +4,4 ± 1,4.** Le meraviglie davano +4,5 ± 3,8 anche nelle partite intere.
- Dannose anche: esploratori spinti -20,7, Libertà al posto di Tradizione -8,7, lavoratori frenati -7,6, guerra spinta -4,0 (errore circa 1,5). Le altre non si distinguono da zero.
- Piano in verifica sulle partite intere: più meraviglie e meno esploratori fino al turno 100 (`strumenti/avvio_verifica.sh`).

**Verifica (1/1/2027, 720 partite intere): il piano d'avvio non passa.** 333 vittorie con il piano e 333 con le reti da sole (0,0 ± 2,1).
- Prime 240: 107 contro 95. Le 480 nuove: 226 contro 238. Il vantaggio iniziale era un caso.
- **Il giudice al turno 100 riconosce i danni grandi, non i guadagni piccoli.** Possibile motivo: le meraviglie alzano subito il punteggio, che il giudice guarda, senza far vincere di più. Le partite brevi servono solo a scartare.
- Riferimento più solido per le reti `lungo`: 46% di vittorie su 720 partite (Tiny 66%, Small 41%, Medium 39%, Large 21%, Huge 0 su 30); 174 eliminati e 213 superati.

## Leve accese solo nel finale (1/1/2027)
Richiesta dell'utente: migliorare anche la parte avanzata. Qui il giudice non serve: le partite si giocano fino in fondo.
- Partite intere con le reti da sole, salvate al turno Quick 150 (`strumenti/finale.py parti`). Si tengono quelle ancora in bilico: vittoria prevista tra il 10% e il 90% dal giudice, che ha imparato da altre partite.
- Da ogni salvataggio si riparte con piani a caso, accesi fino alla fine. 14 leve: le comuni senza Libertà, più lavoratori, mura e spazio (Apollo e pezzi dell'astronave), con spinte tarate sul finale.

**Regola fissata prima di vedere l'esito:** 300 mappe di partenza, poi 10 piani per ogni salvataggio in bilico. Misura: vittoria vera, a parità di salvataggio (`strumenti/finale_esito.py`).
Le leve oltre 2,5 volte l'errore (al massimo 3) formano il piano del finale. Si verifica su mappe nuove con partite intere, insieme al piano d'avvio se quello è passato: 240, poi 720 se non è peggio. È utile solo se la differenza supera il doppio del suo errore.

**Esito (2/1/2027, 1.720 finali da 172 salvataggi): nessuna leva passa la soglia di 2,5 errori.** Reti da sole 44,2%, piani a caso 36,5%.
- Le migliori: meraviglie +6,0 ± 2,8 (frenate -5,5 ± 2,6), cultura frenata +3,8 ± 2,8.
- Dannose: espansione -29,5, lavoratori -19,7, guerra -14,5, scienza -10,6, esercito -6,8 (spinte, errore circa 2,7).
- **La situazione non aggiunge nulla.** Scegliere il piano migliore tra quelli giocati, per salvataggi mai visti, rende +7,3 ± 3,1 guardando la situazione e +6,6 ± 3,1 senza guardarla.
- Quel +6,6 è un'ipotesi nata da questi dati: forse un piano fisso e leggero aiuta.

**Conferma, regola fissata prima di giocarla:** piano fisso con le tre leve coerenti nei due versi (aiutano se spinte, danneggiano se frenate): meraviglie, spazio, felicità, dal turno 150 alla fine.
300 mappe nuove (semi da 11.400.001); da ogni salvataggio in bilico 3 finali con il piano e 2 con le reti da sole, più l'originale (`strumenti/finale_conferma.sh`). Il piano è utile solo se la differenza supera il doppio del suo errore.

**Conferma (2/1/2027): il piano fisso del finale non passa.** 176 salvataggi nuovi, 880 finali più gli originali: piano 42,8%, reti da sole 45,8%, differenza -3,0 ± 2,1.
- Il +6,6 dei dati precedenti era un caso, come il vantaggio iniziale del piano d'avvio.
- Partendo dallo stesso salvataggio, le reti da sole ottengono sempre lo stesso esito nel 65% dei casi.
- **Strada delle spinte fisse chiusa:** difesa, avvio e finale provati su partite intere, nessun guadagno.

## Il merito delle scelte nell'addestramento (2/1/2027)
In `train_decision_rl.py` ogni scelta riceve merito dalla vittoria stimata dalla rete stessa, con lambda 0,95 **per decisione**: il merito si spegne dopo circa 20 decisioni. In turni Quick (mediana su 7 partite): unità 0, minori 1, governo 2, gestione 5, acquisti 8, esercito 13, città 13, civiltà 58. L'esito vero arriva quasi solo attraverso la stima delle reti, la stessa che si è rivelata ingannevole con Onore.
- Ipotesi: le reti si sono fermate perché imparano in buona parte dai propri errori di stima.
- Alternativa: merito calcolato per turno, con il giudice sulla situazione vera al posto della stima delle reti.
- Prima di riaddestrare si misura sulle stesse partite (`strumenti/segnale.py`) quale dei due modi spinge le reti nella direzione delle vittorie vere, su partite non usate per calcolare la spinta.

**Regola fissata prima di vedere l'esito:** 1.000 partite giocate come in addestramento (semi da 11.500.001), 8 reti, 5 gruppi (`strumenti/segnale_esito.py`).
- Modi a confronto: quello di oggi; merito per turno con il giudice, che si spegne in 5, 20 o 60 turni; esito vero senza stime.
- Ogni spinta si calcola su 4/5 delle partite e si misura sulle altre con l'esito vero. Conta il valore "insieme" delle 8 reti, in multipli dell'errore.
- Se il migliore tra i nuovi supera 2 e supera quello di oggi, si riaddestra con quello e si giudica su partite intere. Se supera 2 solo quello di oggi, l'ipotesi è sbagliata. Se nessuno supera 2, 1.000 partite non bastano a distinguerli e il limite è la quantità di segnale.

**Esito (2/1/2027, 1.000 partite, 426 vinte): nessun modo supera 2, non si riaddestra.** Insieme: oggi -0,5; giudice 5/20/60 turni +0,2 / -0,2 / -1,7; esito vero -2,0. Con l'errore calcolato partita per partita (le 8 reti giocano le stesse partite): -0,5; +0,2; -0,3; -1,8; -2,0.
- L'ipotesi non è confermata né smentita: con 1.000 partite nessuna spinta si distingue dal caso.
- Un ciclo di addestramento usa 64 partite: molto meno di quante qui non bastano a vedere una direzione. È una spiegazione plausibile dello stallo di `lungo`.
- Il giudice invece stima bene chi vince: errore quadratico 0,139 contro 0,245 tirando a indovinare.

## Tanti rivali, non mappe grandi (2/1/2027)
Sulle 720 partite di `lungo` la quota di vittorie va letta contro quella alla pari, 1 / (rivali + 1).
- Fino a 7 rivali le reti vincono circa 1,6 volte la quota alla pari, su ogni dimensione di mappa.
- Con 8 o più rivali: 2 vittorie su 47 (alla pari circa 5). Large con 5-7 rivali va bene, con 8 no.
- L'AI integrata al nostro posto: vicina alla quota con pochi rivali, 0 vittorie su 32 con 8 o più.

**Regola fissata prima di vedere l'esito:** 120 mappe nuove (semi da 11.600.001 a 11.602.253) con almeno 8 rivali (il 5% di quelle estratte, anche in addestramento), reti `lungo`, situazione registrata turno per turno (`strumenti/morti.py`).
- Vittorie alla pari attese 12,2. Con al massimo quelle vittorie la debolezza è confermata e diventa il prossimo obiettivo; sopra, non è un problema a parte.
- Le registrazioni servono a vedere quando e come si perde, prima di scegliere il rimedio.

**Esito (2/1/2027): debolezza non confermata, 19 vittorie su 120 contro 12,2 alla pari** (1,6 volte, come con meno rivali). Le 2 su 47 erano un caso.
- Large 10 su 44, Huge 9 su 76. Sconfitte: 58 per vittoria scientifica di un rivale, 43 eliminazioni.
- A Prince le reti vincono quindi circa 1,6 volte la quota alla pari su ogni dimensione e numero di rivali: niente addestramento a parte per le mappe grandi.

## Le reti di oggi a King (2/1/2027)
Le 0 vittorie su 100 a King (sia RL sia AI integrata) sono delle prime reti, nel solo duello contro Roma. Quelle attuali non sono mai state misurate a King.

**Regola fissata prima di vedere l'esito:** reti `lungo`, partite varie, le prime 120 mappe di `eval_lungo` (47 vittorie a Prince).
- Almeno 6 vittorie (5%): King dà abbastanza segnale per entrare come quota delle partite di addestramento.
- Meno di 6: si resta a Prince finché non migliora la sopravvivenza, e si cerca una difficoltà intermedia.
- È una misura: da sola non fa adottare né scartare reti.

**Esito (2/1/2027): 5 vittorie su 120 a King, contro 47 a Prince sulle stesse mappe.** Sotto soglia: si resta a Prince e si cerca una difficoltà intermedia. Le eliminazioni passano da 32 a 70.
- A King i rivali pagano il 15% in meno, partono con una tecnologia e unità extra e usano i valori interni di "Chieftain" invece di quelli di "Prince". Il gioco non ha vie di mezzo.

## Difficoltà a metà strada (2/1/2027)
`RlDifficulty.kt` nel motore (patch 5.0.10, jar `unciv/Unciv-5.0.10-livelli.jar`): il nome `Prince-King-50` mescola al 50% i valori dei due livelli, compresi quelli interni dei rivali; tecnologie e unità extra dal 50% in su. Gli altri livelli non cambiano. Una partita salvata a un livello intermedio non si riprende in un altro processo.
- Perché serve: a Prince l'addestramento è fermo; con rivali più forti ci sono più sconfitte da cui imparare a difendersi, ma a King si vince troppo poco per avere segnale.

**Regola fissata prima di vedere l'esito:** reti `lungo`, le stesse 120 mappe, `Prince-King-50`.
- Da 12 a 36 vittorie (10-30%): si addestra a quel livello. Meno di 12: si prova il 25%. Più di 36: il 75%.
- Dopo l'addestramento si giudica sulle stesse mappe a quel livello **e** a Prince: le reti nuove si adottano solo se vincono di più, oltre 2 errori, almeno in uno dei due e non perdono nell'altro.
