# Paper E manifests

## busbra
- included images: 1875 (benign 1268, malignant 607)
- patients: 1064 (with any malignant image 342; with both labels 0)

## breast
- included images: 252 (benign 154, malignant 98)
- patients: 252 (with any malignant image 98; with both labels 0)
- excluded: normal 4
- verification: confirmed by biopsy 197, confirmed by follow-up care 55

## busi
- included images: 451 (benign 291, malignant 160)
- patients: not identified in source data (one image per lesion after de-duplication)
- marked (callipers/text/etc.): 119; unmarked: 332 (unmarked benign 205, malignant 127)
- excluded: normal 133, duplicate 120, objection:axilla 43, objection:multiclass 17, doppler 11, objection:needle 5

## busuclm
- included images: 227 (benign 156, malignant 71)
- patients: 36 (with any malignant image 17; with both labels 5)
- marked (callipers/text/etc.): 110; unmarked: 117 (unmarked benign 81, malignant 36)
- excluded: normal 419, doppler 36, combined 1
- mask colour vs label mismatches (excluded): 0 []

## sha256
```
4c6fecb86992eab6208706e94d76229ae4d6e818280cf3248f2dd1a9e296e426  breast.csv
d48f762bb06efcc77465a37fdef845a98860ac6911312f7facbe8b570958e2a2  breast_excluded.csv
5b9a9f75d2c8fb8c7bed84fdaebee6e9e9bdd6316b2aa64b38de2fad9732d838  busbra.csv
81d1438cddd74395efe6209e5d799be92b3e7d19dfe7ac971abd2d8e5fe268b0  busbra_excluded.csv
fd5fd9bdf5b5dca677ce3c3239c8484000ae9557f54d6dddf5f367c719cc5a50  busi.csv
c2ce53529c176a3e957b79953299058a7fca7908eb80cceb2968d0826dad761d  busi_excluded.csv
7922ee6a11c1e34cf1404f82e02f5a6d30c1306d5185531de0147315f6eeec5f  busuclm.csv
81e152129922ebf5c6728877cfad619b1fedeb956feb75ba035eb99805b121ab  busuclm_excluded.csv
```
