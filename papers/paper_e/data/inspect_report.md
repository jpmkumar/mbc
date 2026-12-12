# Download inspection — `data/raw/ultrasound`


## breast

- `./` — 2 files; e.g. ['BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx', 'BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip']
- `extracted/` — 0 files; e.g. []
- `extracted/BrEaST-Lesions_USG-images_and_masks/` — 522 files; e.g. ['case001.png', 'case001_tumor.png', 'case002.png', 'case002_tumor.png', 'case003.png']

- files by extension: {'.png': 522, '.xlsx': 1, '.zip': 1}
- archive `BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip` sha256 `c32e49cdfa54042e065582d0cb35978b5fc5e5b5e461b33bf773fb50cfdad355` (69.9 MB)

**Table** `data/raw/ultrasound/breast/BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx`

- columns: ['CaseID', 'Image_filename', 'Mask_tumor_filename', 'Mask_other_filename', 'Pixel_size', 'Age', 'Tissue_composition', 'Signs', 'Symptoms', 'Shape', 'Margin', 'Echogenicity', 'Posterior_features', 'Halo', 'Calcifications', 'Skin_thickening', 'Interpretation', 'BIRADS', 'Verification', 'Diagnosis', 'Classification']
```
 CaseID Image_filename Mask_tumor_filename  Mask_other_filename  Pixel_size           Age               Tissue_composition         Signs                                Symptoms     Shape                         Margin  Echogenicity Posterior_features Halo Calcifications Skin_thickening                                     Interpretation BIRADS                Verification                                                                   Diagnosis Classification
      1    case001.png   case001_tumor.png                  NaN    0.007812            57 heterogeneous: predominantly fat   breast scar family history of breast/ovarian cancer irregular not circumscribed - indistinct heterogeneous          shadowing   no             no             yes   Breast scar (surgery)&Breast scar (radiotherapy)      2 confirmed by follow-up care                                                              not applicable         benign
      2    case002.png   case002_tumor.png                  NaN    0.006462 not available                 homogeneous: fat not available                           not available      oval not circumscribed - indistinct    hypoechoic                 no   no             no              no                             Dysplasia&Fibroadenoma     4b         confirmed by biopsy                                                     Intramammary lymph node         benign
      3    case003.png   case003_tumor.png                  NaN    0.006944            56 heterogeneous: pre
```

## busbra

- `./` — 1 files; e.g. ['BUSBRA.zip']
- `BUSBRA/` — 4 files; e.g. ['10-fold-cv.csv', '5-fold-cv.csv', 'LICENSE.txt', 'bus_data.csv']
- `BUSBRA/Images/` — 1875 files; e.g. ['bus_0001-l.png', 'bus_0001-r.png', 'bus_0002-l.png', 'bus_0002-r.png', 'bus_0003-l.png']
- `BUSBRA/Masks/` — 1875 files; e.g. ['mask_0001-l.png', 'mask_0001-r.png', 'mask_0002-l.png', 'mask_0002-r.png', 'mask_0003-l.png']

- files by extension: {'.png': 3750, '.csv': 3, '.zip': 1, '.txt': 1}
- archive `BUSBRA.zip` sha256 `ba3e6ed19cc37c682d8d39e25435bbf8a555a12cb7e641b5f2117685c95580ff` (133.9 MB)

**Table** `data/raw/ultrasound/busbra/BUSBRA/bus_data.csv`

- columns: ['ID,Case,Histology,Pathology,BIRADS,Device,Width,Height,Side,BBOX']
```
bus_0001-l,1,invasive ductal carcinoma,malignant,4,GE Logiq 7 @10-14MHz,274,353,left,"[91,24,103,79]"
bus_0001-r,1,invasive ductal carcinoma,malignant,4,GE Logiq 7 @10-14MHz,275,353,right,"[102,24,82,79]"
bus_0002-l,2,fibroadenoma,benign,4,GE Logiq 7 @10-14MHz,274,371,left,"[134,142,88,50]"
```
- data rows: 1875

**Table** `data/raw/ultrasound/busbra/BUSBRA/5-fold-cv.csv`

- columns: ['ID', 'Pathology', 'kFold', 'valid_1', 'valid_2', 'valid_3', 'valid_4', 'valid_5']
```
bus_0001-l,malignant,3,1,1,NaN,1,1
bus_0001-r,malignant,3,1,1,NaN,1,1
bus_0002-l,benign,5,1,1,1,1,NaN
```
- data rows: 1875

**Table** `data/raw/ultrasound/busbra/BUSBRA/10-fold-cv.csv`

- columns: ['ID', 'Pathology', 'kFold', 'valid_1', 'valid_2', 'valid_3', 'valid_4', 'valid_5', 'valid_6', 'valid_7', 'valid_8', 'valid_9', 'valid_10']
```
bus_0001-l,malignant,9,1,0,1,1,1,1,1,1,NaN,1
bus_0001-r,malignant,9,0,1,1,1,1,0,1,1,NaN,1
bus_0002-l,benign,3,1,1,NaN,0,1,1,1,1,0,0
```
- data rows: 1875

## busi

- `./` — 2 files; e.g. ['busi_kaggle_aryashah2k.zip', 'busi_pawlowska_issues_k8t3gnx9h6v1.zip']
- `extracted/` — 0 files; e.g. []
- `extracted/Dataset_BUSI_with_GT/` — 0 files; e.g. []
- `issues/` — 0 files; e.g. []
- `issues/Supplementary files DIB-D-23-00350/` — 2 files; e.g. ['List of duplicated images.pdf', 'dataset_comment_list.csv']

- files by extension: {'.png': 1578, '.zip': 2, '.pdf': 1, '.csv': 1}
- archive `busi_kaggle_aryashah2k.zip` sha256 `7fffc86a517934da55021f66641d81383058d26a30adb0ffab3780ca7e52d57d` (204.4 MB)
- archive `busi_pawlowska_issues_k8t3gnx9h6v1.zip` sha256 `81a833903b48b8caf1e0cfc86884abb00408ed8287d08634a09702245c2f4c19` (17.9 MB)

**Table** `data/raw/ultrasound/busi/issues/Supplementary files DIB-D-23-00350/dataset_comment_list.csv`

- columns: ['\ufeffID', 'Filename', 'Objection', 'Annotation']
```
{1&318},{benign (1)&benign (318)},,text
{2&319},{benign (2)&benign (319)},,overlay
{3&320},{benign (3)&benign (320)},,text
```
- data rows: 587

## busuclm

- `./` — 1 files; e.g. ['bus_uclm_v3.zip']
- `extracted/` — 0 files; e.g. []
- `extracted/BUS-UCLM Breast ultrasound lesion segmentation dataset/` — 0 files; e.g. []

- files by extension: {'.png': 1366, '.zip': 1, '.csv': 1}
- archive `bus_uclm_v3.zip` sha256 `7cb15270f1a2c920b4cd89122acc5dd399eae0fe545893a44596676225ac313e` (336.7 MB)

**Table** `data/raw/ultrasound/busuclm/extracted/BUS-UCLM Breast ultrasound lesion segmentation dataset/BUS-UCLM/INFO.csv`

- columns: ['\ufeffImage', 'Resolution', 'Label', 'Doppler', 'Marks', 'Combined']
```
ALWI_000.png,856x606,Benign,No,Yes,No
ALWI_001.png,856x606,Normal,No,No,No
ALWI_002.png,856x606,Benign,No,No,No
```
- data rows: 683
