# Cohort survey

## BUSI (Kaggle aryashah2k copy)
- benign: images 437, masks 454, extra masks 17
- malignant: images 210, masks 211, extra masks 1
- normal: images 133, masks 133, extra masks 0
- top-level entries: ['benign', 'malignant', 'normal']

## Pawlowska BUSI issue list
- raw columns ["'ID'", "'Filename'", "'Objection'", "'Annotation'"]
- rows 587; columns ['ID', 'Filename', 'Objection', 'Annotation']
- Objection values:
Objection
<blank>       529
axilla         44
multiclass      8
needle          6
- Annotation values:
Annotation
<blank>                  436
text                      52
measurement               46
measurement&text          24
pictogram                 11
overlay                    9
doppler                    3
measurement&doppler        2
measurement&pictogram      2
doppler&text               1
measurement&overlay        1
- rows listing >1 file (duplicate groups): 153
- distinct filenames mentioned: 780
- by class prefix: {'malignant': 210, 'normal': 133, 'benign': 437}
- duplicate groups mixing classes: 8
- sample rows with an Objection:
               ID                                   Filename   Objection   Annotation
41   {42&131&488}  {benign (42)&benign (131)&malignant (51)}  multiclass          NaN
84   {85&164&489}  {benign (85)&benign (164)&malignant (52)}  multiclass          NaN
103         {106}                             {benign (106)}      axilla          NaN
132         {166}                             {benign (166)}      axilla          NaN
163     {199&248}                {benign (199)&benign (248)}      axilla      overlay
169     {205&262}                {benign (205)&benign (262)}      axilla         text
171     {207&256}                {benign (207)&benign (256)}      axilla         text
174     {210&298}                {benign (210)&benign (298)}      axilla      overlay
181     {217&268}                {benign (217)&benign (268)}      axilla  measurement
182     {218&296}                {benign (218)&benign (296)}      axilla  measurement

## BrEaST
- rows 256, unique CaseID 256
Classification
benign       154
malignant     98
normal         4
- with other-lesion masks: 7; without tumor mask: 4
Verification
confirmed by biopsy            197
confirmed by follow-up care     55
not applicable                   4
- Verification x Classification:
Classification               benign  malignant  normal
Verification                                          
confirmed by biopsy              99         98       0
confirmed by follow-up care      55          0       0
not applicable                    0          0       4
- image files on disk 256; listed images missing on disk: 0

## BUS-UCLM
- raw columns ["'Image'", "'Resolution'", "'Label'", "'Doppler'", "'Marks'", "'Combined'"] -> ['Image', 'Resolution', 'Label', 'Doppler', 'Marks', 'Combined']
- rows 683, filename prefixes 38
Label
Normal       419
Benign       174
Malignant     90
- Doppler: {'No': 646, 'Yes': 36, 'Y': 1}
- Marks: {'No': 529, 'Yes': 154}
- Combined: {'No': 677, 'Yes': 6}
- Resolution: {'856x606': 683}
- lesion images 264; patients by label: {'Benign': 24, 'Malignant': 17}
- patients with both benign and malignant images: 5
- lesion images with Doppler: 35, with Marks: 144
- folder contents: ['INFO.csv', 'images', 'masks']
