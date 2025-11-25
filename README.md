# Segregation across scales

This repository accompanies Sahasrabuddhe and Lambiotte (2025) and implements the methodology to decompose segregation into contributions of different spatial and demographic scales.

# Requirements

The code was written under Python 3.12.8. The core tools rely on `numpy` (1.26.4). The data analysis further uses `pandas` and `geopandas` for data manipulation, and `matplotlib` and `seaborn` for visualisations.

# General Usage

The notebook `analysis.ipynb` demonstrates the general use of the methods by means of analysing census data from England and Wales. It reproduces Figs 2-5 of the accompanying paper.

# Data

This repository contains data from the 2021 census of England and Wales collected by the Office for National Statistics (ONS), whom we thank for making it public. For details on the data, please consult the accompanying paper.

Files in the `data` folder:
- `ethnic_group_lookup.csv`: A lookup from integer IDs of the 19 ethnic identities to their names.
- `geo_hierarchy.csv`: A lookup table to connect the nested administrative spatial scales from Output Areas (OAs) to Lower-layer Super Output Areas (LSOAs) to Middle-layer Super Output Areas (MSOAs) to Local Authority Districts (LADs).
- `lad_name_lookup.csv`: A lookup from the LAD code to its name.
- `lsoa_name_lookup.csv`: A lookup from LSOA code to name.
- `msoa_name_lookup.csv`: A lookup from MSOA code to name.
- `oa_ethnic_groups.csv`: The population counts from the census. Each row corresponds to an OA with population counts for each of the 19 fine ethnic identities.
- `oa_geometry.zip`: The shapefile for the geographies of the OAs.