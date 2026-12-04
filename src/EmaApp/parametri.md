# Parametri della diagnostica

Cosa misura `tools/diagnostica.py`, quando un valore è buono e cosa fare quando
non lo è. Serve a capire **in quale fase** la ricostruzione va storta: foto,
COLMAP o gsplat.

```bash
python tools/diagnostica.py data/sala                 # tutto quello che trova nella cartella
python tools/diagnostica.py data/sala --gpu           # in più: rende ogni foto con lo splat (ambiente gpu)
python tools/diagnostica.py data/sala --risultati data/sala/results_30k   # una prova precisa
```

Funziona anche a metà lavoro: se mancano `sparse/` o `results*/`, salta quelle
fasi. Con `--gpu` serve l'ambiente `gpu` e la cartella `ckpts/` del training.

## Come leggere il report

| Simbolo | Significato |
|---|---|
| ✓ | dentro la soglia |
| ⚠ | da controllare |
| ✗ | quasi certamente un problema |
| · | solo informazione, nessuna soglia |

**I problemi si risolvono dall'alto.** Il riepilogo finale li elenca nell'ordine
della pipeline: foto mosse → poche feature → foto scartate da COLMAP → buchi
nello splat. Correggere una soglia di gsplat quando il problema sono le foto non
serve a niente.

### Dal sintomo al parametro

| Cosa si vede | Dove guardare |
|---|---|
| Buchi o zone vuote nello splat | 4. foto scartate e i loro gruppi; 2. foto collegate |
| Splat sfocato ovunque | 1. lato lungo, foto mosse; 5. PSNR, calo della loss |
| Nebbia o macchie che galleggiano | 1. salti di esposizione; 6. gaussiane attaccate alle camere; 5b. differenza training − valutazione |
| Strisce e aghi quando ci si sposta | 2. coppie senza parallasse; 4. angolo di triangolazione; 6. gaussiane ad ago |
| Bello sul percorso, brutto lontano | è normale: il PSNR misura solo le viste vicine al percorso (vedi sotto) |
| Scena storta o capovolta in Unity | 4. verticale |
| Distanze sbagliate | 4. scala (sim3.txt), differenza tra le coppie di scala |
| COLMAP posiziona poche foto | 1. nitidezza; 2. feature, foto collegate, gruppi non collegati |

### SNR e PSNR non sono la stessa cosa

- **SNR** (rapporto segnale/rumore) riguarda **le foto di partenza**: quanto
  rumore c'è rispetto alla luminosità. Lo calcola la sezione 1.
- **PSNR** (rapporto segnale/rumore di picco) riguarda **lo splat**: quanto la
  foto resa da gsplat somiglia alla foto vera. Lo calcolano le sezioni 5 e 5b.

Entrambi sono in decibel e più alto è meglio. Per il PSNR, +3 dB vuol dire
errore quadratico medio dimezzato; per l'SNR, +6 dB vuol dire rumore dimezzato.

---

## 1. Immagini (`images/`)

| Parametro | Cosa misura | Buono | Se è fuori soglia |
|---|---|---|---|
| Immagini nella cartella | File immagine in `images/` | – | – |
| Risoluzioni | Dimensioni diverse presenti | una sola | Con `single_camera 1` COLMAP usa una camera per tutte: foto di lenti o dimensioni diverse vanno separate |
| Lato lungo | Lato più lungo, in pixel (mediana) | ≥ 1200 (⚠ < 1200, ✗ < 800) | Meno pixel = meno feature, meno punti, splat meno nitido. Estrarre i frame a ~1600 px |
| Foto in verticale | Quota di foto più alte che larghe | ≤ 50% | Il piano chiede foto orizzontali: più campo visivo in orizzontale, più sovrapposizione |
| Rotazione solo in EXIF | Foto girate solo dal tag EXIF, non nei pixel | 0 | COLMAP e gsplat leggono i pixel: raddrizzarle con `ImageOps.exif_transpose` (PIANO_AZIONE, passo 1) |
| Nitidezza | Varianza del Laplaciano (quanto dettaglio fine c'è), su immagine ridotta a ≤ 1024 px | – | Dipende da soggetto e risoluzione: confrontarla solo dentro la stessa scena |
| Foto con poco dettaglio | Nitidezza < 50% della mediana della scena | ≤ 10% (✗ > 25%) | Foto mosse, sfocate **o** di superfici lisce. In entrambi i casi COLMAP non ci trova punti |
| Foto mosse | Nitidezza < 50% della mediana delle 10 foto vicine (±5) | ≤ 5% (✗ > 15%) | Le vicine hanno lo stesso soggetto, quindi qui conta solo il mosso. Più lenti, più luce. Una serie lunga di foto mosse (> 5 di fila) non si vede qui, ma in "poco dettaglio" |
| Luminosità media | Media dei grigi 0–255 | – | Solo per riferimento |
| Variazione luminosità | Deviazione standard / media della luminosità tra tutte le foto | – | Informativa: cambia anche passando da una stanza buia a una chiara |
| Salti di esposizione | Foto la cui luminosità cambia > 15% rispetto alla precedente | ≤ 2% delle foto (✗ > 5%) | Esposizione non bloccata (AE lock). gsplat crea nebbia per spiegare foto più chiare o più scure |
| Pixel bruciati o neri | Foto con più del 5% di pixel ≥ 250 o ≤ 5 | ≤ 5% delle foto (✗ > 15%) | Finestre e lampade in controluce, zone buie: niente feature né colori affidabili |
| Contrasto | Deviazione standard dei grigi (mediana) | – | Basso = immagini piatte, poche feature |
| Rumore σ | Rumore stimato con il metodo di Immerkær, alla risoluzione originale | – | Telefoni e video lo riducono già: è una stima per confrontare prove |
| SNR | 20·log₁₀(luminosità / σ), in dB (mediana e caso peggiore) | ≥ 30 dB (✗ < 20) | Foto rumorose: più luce, niente modalità notte |
| Foto quasi identiche | Differenza media dalla foto precedente < 1,5 livelli di grigio (su miniature) | ≤ 5% (✗ > 20%) | Camera ferma: frame inutili che sbilanciano il training. Toglierli o abbassare fps |
| Salti grandi tra foto | Differenza dalla precedente > 3 × la mediana e > 20 livelli di grigio | ⚠ se > 5% delle foto | La camera si sposta troppo tra due frame: aumentare fps o muoversi più piano |

## 2. COLMAP: feature e matching (`database.db`)

| Parametro | Cosa misura | Buono | Se è fuori soglia |
|---|---|---|---|
| Immagini nel database | Foto su cui è stato fatto `feature_extractor` | = foto nella cartella | Foto aggiunte dopo: rifare COLMAP cancellando `database.db` |
| Camere nel database | Numero e modello di camere | 1 | Più camere: manca `--ImageReader.single_camera 1` o le foto hanno dimensioni diverse |
| Focale nota da EXIF | Se COLMAP ha letto la focale dalle foto | – | Senza EXIF (frame di video) COLMAP parte da 1,2 × lato lungo e la stima. Le coppie risultano `UNCALIBRATED`: è normale |
| Feature SIFT per foto | Punti caratteristici trovati per foto (mediana, minimo, 10° percentile) | ≥ 1500 (✗ < 500) | Foto piccole, mosse o senza texture. Elenca anche le foto sotto 300 |
| Coppie confrontate | Coppie di foto confrontate e tipo di matcher | – | `exhaustive` le confronta tutte; `sequential` solo le vicine nel tempo |
| Coppie verificate | Coppie con una geometria valida e ≥ 15 corrispondenze affidabili (inlier) | – | In un percorso lungo è normale che siano poche rispetto alle confrontate |
| Tipo di geometria | Come COLMAP spiega ogni coppia: `CALIBRATED` / `UNCALIBRATED` (movimento vero, buono), `PLANAR` (piano con spostamento), `PANORAMIC` (solo rotazione), `PLANAR_OR_PANORAMIC` (non distinguibile), `WATERMARK` (scritta fissa nell'immagine, scartata) | – | Vedi la riga sotto |
| Coppie senza parallasse | Quota di coppie verificate `PANORAMIC` o `PLANAR_OR_PANORAMIC` | ≤ 25% (✗ > 50%) | Si è girato sul posto senza spostarsi, oppure si inquadrano solo pareti piatte. Senza parallasse non si ricava la profondità. Spostarsi di 30–50 cm tra le foto |
| Inlier per coppia | Corrispondenze affidabili per coppia verificata (mediana) | ≥ 100 (✗ < 40) | Poca sovrapposizione o poche feature |
| Inlier / match grezzi | Quota di corrispondenze trovate che resistono alla verifica geometrica (mediana) | ≥ 50% (✗ < 30%) | Molti match sbagliati: piastrelle, griglie, riflessi, superfici ripetitive |
| Foto collegate | Con quante altre foto ogni foto ha una coppia verificata (mediana, minimo) | ≥ 10 (✗ < 4) | Poca sovrapposizione: servono foto con circa il 70% in comune |
| Foto isolate / deboli | Foto con 0 o 1–2 coppie verificate | – | Quasi sicuramente verranno scartate dal mapper |
| Gruppi non collegati | Gruppi di foto che non hanno coppie con il resto | 1 (✗ > 1) | COLMAP non può unirli: servono foto di collegamento tra le zone |

## 3. COLMAP: ricostruzione (mapper)

| Parametro | Cosa misura | Buono | Se è fuori soglia |
|---|---|---|---|
| Modelli prodotti | Quanti modelli ha scritto il mapper (`sparse_raw/0`, `1`…) e quante foto ha ciascuno | 1 | Se i modelli in più contengono solo foto già nel principale, sono tentativi falliti: si ignorano (·) |
| Foto solo in un altro modello | Foto finite in un modello diverso da quello usato da gsplat | 0 (✗ > 5% delle foto) | La scena si è spezzata: quelle foto non entrano nel training. Servono foto di collegamento |
| gsplat usa il modello più grande | Se `sparse/0` ha almeno tante foto quante il modello più grande | sì | gsplat legge **solo** `sparse/0`: se il più grande è un altro, ripartire da quello per i passi 2b–2c |
| Tentativi scartati | Ricostruzioni abbandonate (da `log_mapper.txt`) e motivo: `no initial pair` (nessuna coppia di partenza), `bad initial pair`, `insufficient size` (troppo piccola) | pochi | Molti tentativi = coppie di partenza deboli. Spesso va insieme a poche feature e poca parallasse |
| Tentativi di aggiungere una foto falliti | Righe `Could not register` nel log | – | Le foto vedono pochi punti già ricostruiti |
| Vincoli rilassati | COLMAP ha abbassato le pretese per la coppia iniziale | – | Stesso segnale: poche coppie davvero buone |

## 4. Modello finale (`sparse/0`, quello che legge gsplat)

| Parametro | Cosa misura | Buono | Se è fuori soglia |
|---|---|---|---|
| Foto posizionate / quota | Foto nel modello rispetto a quelle nella cartella | ≥ 95% (✗ < 80%) | Le foto scartate non entrano nel training: lì lo splat sarà vuoto o sbagliato |
| Gruppi di foto scartate | Per ogni serie di foto scartate: nitidezza e feature rispetto alla mediana, foto collegate, quota di coppie senza parallasse | – | **È la riga che dice perché.** Nitidezza o feature basse → foto mosse o lisce. Nitidezza e feature normali ma poche foto collegate → zona nuova raggiunta troppo in fretta. Molte coppie senza parallasse → si è girato sul posto |
| Punti 3D | Punti della nuvola sparsa | – | Diventano le gaussiane iniziali |
| Errore di riproiezione | Distanza media in pixel tra dove un punto si vede nella foto e dove il modello lo rimette | ≤ 1 px (✗ > 1,5) | Pose o calibrazione imprecise: foto mosse, rolling shutter, lenti diverse. Elenca anche le foto con l'errore più alto |
| Foto per punto (track) | Da quante foto è visto ogni punto (media) | ≥ 4 (✗ < 3) | Punti visti da poche foto sono poco affidabili |
| Punti visti da ogni foto | Punti 3D per foto (mediana, minimo) | ≥ 300 (✗ < 100) | La posa della foto è poco vincolata |
| Angolo di triangolazione | Per ogni punto, l'angolo massimo tra i raggi delle foto che lo vedono (mediana, su max 30.000 punti) e quota sotto 2° | ≥ 4° (✗ < 2°) | Poca parallasse: profondità incerta e gaussiane ad ago. Spostarsi di più, girare attorno agli oggetti |
| Camera | Modello, focale (fx, fy), centro ottico (cx, cy), campo visivo, distorsione (k1, k2, p1, p2) | – | Un telefono, con la lente principale, ha circa 65–75° sul lato lungo (meno nei video, che sono ritagliati) |
| \|fx/fy − 1\| | Differenza tra focale orizzontale e verticale | ≤ 3% (✗ > 8%) | Calibrazione instabile: provare `--ImageReader.camera_model SIMPLE_RADIAL` |
| Centro ottico spostato | Distanza di cx, cy dal centro dell'immagine | ≤ 5% | Foto ritagliate o lenti diverse |
| Pixel tenuti dopo la correzione | Quanta immagine resta dopo che gsplat corregge la distorsione e ritaglia i bordi (come fa lui) | ≥ 85% (✗ < 70%) | Distorsione stimata troppo grande: provare `SIMPLE_RADIAL` o `PINHOLE` |
| Percorso | Lunghezza del percorso della camera, passo e rotazione mediani tra foto consecutive | – | In metri solo dopo il passo 2c |
| Passo più lungo / mediano | Il salto più grande tra due foto **consecutive** (senza scartate in mezzo) | ≤ 5× (✗ > 10×) | Due foto vicine nel tempo ma lontane nel modello: posa sbagliata. Controllarle in `colmap gui` |
| Rotazioni sul posto | Passi con rotazione > 5° e spostamento < 25% del passo mediano | ⚠ se > 10% dei passi | Girare sul posto non dà parallasse |
| Ingombro dei punti | Dimensioni X × Y × Z della nuvola (2°–98° percentile) | – | Dopo il passo 2c sono metri: confrontarle con la stanza vera |
| Punti molto lontani | Punti oltre 5 volte la distanza tipica dal centro delle camere | – | Pochi è normale (finestre, punti sbagliati) |
| Scala (`sim3.txt`) | Fattore applicato da `model_transformer` | ≠ 1 | Scala 1 = modello **non in metri** (✗): fare il passo 2c |
| Differenza tra le coppie di scala | Da `scala.txt` (`tools/scala_da_foto.py`) | ≤ 3% | Una misura o una foto di scala è sbagliata: rifarle |
| Verticale | Media dell'asse "giù" di tutte le foto, confrontata con −Y (Y in alto) | ≤ 5° (✗ > 15°) | Scena storta: rifare `model_orientation_aligner`, provare l'altro `--method`. Se risulta "Y verso il BASSO" manca la rotazione di 180° del passo 2c e Unity vedrà la scena capovolta. Presuppone che in media il telefono fosse tenuto dritto |

## 5. gsplat: training (`results*/`)

Senza `--risultati` lo script analizza la prova più recente e, se ce ne sono
altre, le mette in una tabella per confrontarle.

| Parametro | Cosa misura | Buono | Se è fuori soglia |
|---|---|---|---|
| Configurazione | Strategia, passi, cap-max, data-factor, test-every, grado SH (da `cfg.yml`) | – | `normalize_world_space` attivo = ✗ (metri persi); `antialiased` = ⚠ (i plugin Unity non lo usano) |
| Foto per training / valutazione | gsplat ordina le foto per nome e ne tiene fuori una ogni `test-every` | – | Con `--test-every 1000` quasi tutte vanno nel training |
| Gaussiane iniziali | Punti di COLMAP da cui parte lo splat | ≥ 20.000 (✗ < 5.000) | Lo splat parte povero: servono più feature (foto più grandi e nitide) |
| PSNR | Somiglianza media tra foto vera e foto resa, sulle foto di valutazione (dB) | ≥ 25 (✗ < 20) | Prima controllare le fasi 1–4 |
| SSIM | Somiglianza di struttura (bordi, texture), da 0 a 1 | ≥ 0,85 (✗ < 0,75) | Dettagli persi o deformati |
| LPIPS | Differenza percepita da una rete neurale, **più basso è meglio** | ≤ 0,25 (✗ > 0,40) | Immagini sfocate o con artefatti visibili |
| Tempo di render | Millisecondi per foto in gsplat | – | Indicativo: Unity usa un altro renderer |
| Gaussiane finali / % di cap-max | Quante gaussiane, rispetto al limite | – | Al 98% del limite si può alzare `--strategy.cap-max`, se la memoria lo permette |
| Memoria GPU, tempo di training | Picco di memoria e durata | – | Per scegliere cap-max e passi |
| PSNR per foto di valutazione | Ricalcolato dai render salvati in `renders/` (a sinistra la foto, a destra il render) | – | Le foto peggiori indicano le zone deboli. Può differire di ~0,1 dB da gsplat perché i render sono PNG a 8 bit |
| Loss finale | Errore di training medio nell'ultimo 10% dei passi (da TensorBoard) | – | Per confrontare prove sulla stessa scena |
| Calo della loss | Quanto scende la loss tra 70–80% e 90–100% dei passi | – | Se scende ancora più del 3%, più passi (30.000) miglioreranno lo splat |
| Correlazioni | Correlazione di Spearman (ρ, da −1 a 1) tra il PSNR di ogni foto e le altre misure. Solo con ≥ 15 foto con PSNR, quindi di solito con `--gpu` | – | ← segna \|ρ\| ≥ 0,4. Per esempio ρ positivo con la nitidezza = le foto mosse sono quelle rese peggio |

**Attenzione al PSNR.** Le foto di valutazione stanno in mezzo a quelle di
training, sullo stesso percorso. Il PSNR dice quanto è bello lo splat **vicino
al percorso**, non nei punti di teleport lontani da dove si è passati. Un PSNR
alto non garantisce una bella vista a 360°.

### 5b. Render di tutte le foto (`--gpu`)

Carica l'ultimo checkpoint, prepara le foto come gsplat (correzione della
distorsione e ritaglio) e rende **ogni** foto, di training e di valutazione.
Il checkpoint è salvato un passo prima della valutazione di gsplat: i numeri
possono differire di ~0,1 dB da quelli della sezione 5, ma sono quelli dello
splat esportato.

| Parametro | Cosa misura | Buono | Se è fuori soglia |
|---|---|---|---|
| PSNR medio training / valutazione | PSNR sulle foto usate per il training e su quelle tenute fuori | – | – |
| Differenza training − valutazione | Quanto lo splat è migliore sulle foto viste in training | ≤ 3 dB (✗ > 6) | Lo splat impara le foto a memoria: pose imprecise, zone viste da poche foto, oggetti mossi tra una foto e l'altra |
| Foto rese peggio | Le foto con il PSNR più basso | – | Guardarle: spesso sono ai bordi delle zone scartate o mosse |

## 6. Splat (`.ply`)

Analizza l'ultimo `.ply` in `ply/`. "Visibili" = gaussiane con opacità > 0,1,
quelle che si vedono davvero.

| Parametro | Cosa misura | Buono | Se è fuori soglia |
|---|---|---|---|
| File | Dimensione e grado delle armoniche sferiche (SH, colori che cambiano con la vista) | – | Circa 240 MB ogni milione di gaussiane con SH 3 |
| Gaussiane con NaN/infinito | Valori non validi | 0 | Training instabile: rifarlo |
| Opacità mediana / quasi trasparenti | Quota di gaussiane con opacità < 0,05 | con `default`: ≤ 30% (✗ > 50%) | Con `mcmc` è normale (la regolarizzazione dell'opacità le spinge in basso): pesano sul render, si possono togliere in SuperSplat |
| Ad ago | Visibili con l'asse più lungo > 10 × quello medio | ≤ 15% (✗ > 30%) | Viste da pochi angoli: strisce quando ci si sposta dal percorso |
| Ingombro dello splat | X × Y × Z delle visibili (1°–99° percentile) | – | In metri se la scala è stata applicata |
| Giganti | Visibili con raggio (σ) > 5% della diagonale della nuvola COLMAP | ≤ 1% (✗ > 5%) | Macchie grandi e sfocate dove le foto sono poche o lontane |
| Lontane dai punti COLMAP | Visibili fuori dall'ingombro dei punti COLMAP allargato del 50% | ≤ 5% (✗ > 15%) | Sfondo fuori dalle finestre o floaters: pulire in SuperSplat |
| Attaccate alle camere | Visibili più vicine a una camera del 10% della profondità tipica della scena | ≤ 2% (✗ > 5%) | Floaters davanti all'obiettivo: compensano foto incoerenti (esposizione, pose, oggetti mossi). Pulire e correggere la causa |

Se il training è stato fatto senza `--no-normalize-world-space`, il `.ply` è in
coordinate diverse da COLMAP e i confronti con le camere vengono saltati.

## 7. Tempi

Durata di ogni fase, presa dalle righe `Elapsed time` dei file `log_*.txt`. Il
tempo di training è nella sezione 5. I log esistono solo se i comandi sono stati
lanciati salvando l'output, per esempio:

```bash
colmap mapper ... 2>&1 | tee $S/log_mapper.txt
```

---

## File prodotti (`SCENA/diagnostica/`)

| File | Contenuto |
|---|---|
| `report.txt` | Il testo stampato a schermo |
| `report.json` | Tutti i numeri per sezione e l'elenco dei problemi: per confrontare due prove |
| `per_immagine.csv` | Una riga per foto (colonne sotto) |
| `per_immagine.png` | Le misure principali foto per foto. Le bande rosse sono le foto scartate da COLMAP: si vede subito cosa succede prima e dopo un buco |
| `training.png` | Loss, numero di gaussiane e memoria durante il training (serve TensorBoard, ambiente `gpu`) |

### Colonne di `per_immagine.csv`

| Colonna | Significato |
|---|---|
| `nome` | Nome del file |
| `registrata` | 1 se la foto è nel modello usato da gsplat |
| `modello_raw` | In quale modello del mapper è finita (`0`, `1`, `0+1`…) |
| `split` | `train` o `val` per gsplat |
| `larghezza`, `altezza` | Pixel |
| `nitidezza`, `nitidezza_rel_vicine` | Varianza del Laplaciano; rapporto con la mediana delle 10 foto vicine |
| `poco_dettaglio`, `mossa` | 1 se sotto il 50% della mediana della scena / delle vicine |
| `luminosita`, `saturati_pct`, `neri_pct`, `contrasto` | Esposizione |
| `rumore_sigma`, `snr_db` | Rumore stimato e SNR |
| `diff_dalla_prec` | Differenza media dalla foto precedente (0–255) |
| `keypoints` | Feature SIFT |
| `vicini`, `inlier_tot` | Foto collegate e totale delle corrispondenze affidabili |
| `coppie_senza_parallasse_pct` | % delle coppie della foto spiegate da sola rotazione o da un piano |
| `osservazioni_3d` | Punti 3D visti |
| `errore_riproiezione_px` | Errore medio della foto |
| `profondita_mediana` | Distanza mediana dei punti visti (unità del modello) |
| `passo_dalla_prec`, `rotazione_dalla_prec_deg` | Spostamento e rotazione rispetto alla foto registrata precedente |
| `psnr_val` | PSNR dai render di valutazione di gsplat |
| `psnr_render`, `ssim_render` | PSNR e SSIM di ogni foto (solo con `--gpu`) |

## Le soglie

Le soglie sono **regole pratiche**, scelte da quello che di solito funziona con
COLMAP e 3DGS, non valori ufficiali. Sono tutte nel dizionario `SOGLIE` in cima
allo script, nella forma (attenzione, grave). Il modo più affidabile di usarle è
**confrontare due prove della stessa scena** (`report.json`): se un parametro
migliora e lo splat migliora, quel parametro conta per la nostra sala.
