# BreakHis

The Breast Cancer Histopathological Image Classification (BreakHis) is composed of 9,109 microscopic images of breast tumor tissue collected from 82 patients using four total optical magnifying factors (`40X`, `100X`, `200X`, and `400X`), defined by Spanhol et al. (2016) as the microscope objective magnification (`4x`, `10x`, `20x`, and `40x`) multiplied by a 10× ocular eyepiece. By default, this benchmark uses only the `40X` total magnification subset (4x microscope objective; 1,995 images across all 8 classes, or 1,471 images across the 4 benchmark classes below) to keep published benchmark scores comparable; higher magnifications can be selected via the `magnifications` argument. This database has been built in collaboration with the P&D Laboratory, Pathological Anatomy and Cytopathology, Parana, Brazil.

The dataset is divided into two main groups: benign tumors and malignant tumors. The original dataset contains four histological distinct types of benign breast tumors: adenosis (A), fibroadenoma (F), phyllodes tumor (PT), and tubular adenona (TA); and four malignant tumors (breast cancer): carcinoma (DC), lobular carcinoma (LC), mucinous carcinoma (MC) and papillary carcinoma (PC).

Given that patient counts for some classes are very low (e.g. 3 for PT), we only use classes with at least 7 patients for this benchmark: TA, MC, F & DC.

## Raw data

### Key stats

|                                |                             |
|--------------------------------|-----------------------------|
| **Modality**                   | Vision (WSI patches)        |
| **Task**                       | Multiclass classification (4 classes) |
| **Cancer type**                | Breast                      |
| **Data size**                  | 4 GB                        |
| **Image dimension**            | 700 x 460                   |
| **Magnification (μm/px)**      | 4x objective / 40X total (0.49) |
| **Files format**               | `png`                       |
| **Number of images**           | 1471                        |


### Magnification

BreakHis folder and file names (`40X`, `100X`, `200X`, `400X`) report **total optical magnification** (microscope objective × 10× ocular), not the microscope objective alone (Spanhol et al., 2016):

| Dataset subset (total magnification) | Microscope objective | Effective pixel size (μm/px) | Default in *eva* |
|--------------------------------------|----------------------|------------------------------|------------------|
| `40X`                                | 4x                   | 0.49                         | Yes              |
| `100X`                               | 10x                  | 0.20                         | No               |
| `200X`                               | 20x                  | 0.10                         | No               |
| `400X`                               | 40x                  | 0.05                         | No               |

### Splits

The data source provides train/validation splits. There is no overlap of patients between the splits, and a stratified distribution of the classes is approximated (extact stratification is not possible due to the patient separation constraint).

| Splits   | Train            | Validation      |
|----------|------------------|-----------------|
| #Samples | 1132 (76.95%)    | 339 (23.04%)    |



### Organization

The BreakHis data is organized as follows:

```
BreaKHis_v1
├── histology_slides
│   ├── breast
|   │   ├── benign
|   │   |   ├── SOB
|   │   |   |   ├── adenosis
|   │   |   |   ├── fibroadenoma
|   │   |   |   └── ...
```


## Download and preprocessing
The `BreakHis` dataset class supports downloading the data during runtime through setting the environment variable `DOWNLOAD_DATA=true`.

## Relevant links

* [Official Source](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/)

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)