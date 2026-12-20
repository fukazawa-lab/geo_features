# A Nationwide 1-km Mesh Spatial Feature Database for Japan

**Yusuke Fukazawa, Sophia University, Japan**

This project provides a nationwide spatial feature database for geospatial data analysis, machine learning, education, and research. Geographical data from multiple sources are integrated using Japan's standard third-level regional mesh (approximately 1 km).

## Google Colab notebooks

| Notebook | Description |
| --- | --- |
| [Spatial Feature Database Construction](https://colab.research.google.com/drive/15ip1lknhxHz3_Pmw0kWm8PzmN-cOs3AY?usp=sharing) | Construct the nationwide spatial feature database from the original datasets. |
| [Spatial Prediction Using the Feature Database](https://colab.research.google.com/drive/15qnBq-AvkO0dOy3wt34MVChCCc809cr0?usp=sharing) | Conduct classification, regression, map visualization, and SHAP-based feature interpretation. |

The prediction notebook downloads the precomputed database, so it is not necessary to run the construction notebook before starting the prediction exercises.

## Spatial feature database

- Output file: `japan_mesh_features.csv`
- Spatial unit: Standard third-level regional mesh (approximately 1 km)
- Geographic coverage: Japan
- Number of mesh records: 388,757
- Number of spatial features: 501
- Number of metadata columns: 6

| Feature group | Number | Examples |
| --- | ---: | --- |
| Terrain | 6 | Elevation, slope angle |
| Population Census | 50 | Population, age distribution, household composition |
| OpenStreetMap area | 101 | Forest area, building footprint area, land use |
| OpenStreetMap length | 97 | Road length, railway length, waterway length |
| OpenStreetMap count | 247 | Traffic signals, shops, schools, public facilities |
| **Total** | **501** | |

The database uses the eight-digit mesh code as its primary key. Polygon areas, line lengths, and object counts are aggregated for each mesh. OSM counts represent mapped objects, not necessarily independently verified real-world facilities.

## Original data sources

| Data source | Reference date | License or terms of use |
| --- | --- | --- |
| [National Land Numerical Information: Elevation and Slope (G04-a)](https://nlftp.mlit.go.jp/ksj/gml/datalist/KsjTmplt-G04-a.html) | 2011 edition | [MLIT terms of use / PDL 1.0](https://nlftp.mlit.go.jp/ksj/other/agreement.html) |
| [Population Census, Statistics Bureau of Japan / e-Stat](https://www.e-stat.go.jp/gis/statmap-search) | 2020 | [e-Stat terms of use](https://www.e-stat.go.jp/terms-of-use) |
| [OpenStreetMap via Geofabrik](https://download.geofabrik.de/asia/japan.html) | Downloaded on November 26, 2026 | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| [Municipality-to-mesh correspondence tables](https://www.stat.go.jp/data/mesh/m_itiran.html) (mesh index) | 2020 municipal boundaries | [Statistics Bureau website terms](https://www.stat.go.jp/info/riyou.html) |

Downloading a newer OSM extract may produce different feature values.

## Spatial prediction examples

Four use cases demonstrate how the same feature database can be applied to different geographical phenomena.

| Use case | Task | Study area | Observation file | Data source and license |
| --- | --- | --- | --- | --- |
| Fatal traffic accidents | Binary classification | Tokyo | `accident.csv` | [National Police Agency, 2025](https://www.npa.go.jp/publications/statistics/koutsuu/opendata/2025/opendata_2025.html); [PDL 1.0-based terms](https://www.npa.go.jp/rules/index.html) |
| Landslides | Binary classification | Atsuma, Abira, and Mukawa, Hokkaido | `landslide.csv` | [GSI, 2018 Hokkaido Eastern Iburi Earthquake](https://www.gsi.go.jp/BOUSAI/H30-hokkaidoiburi-east-earthquake-index.html); [PDL 1.0 and applicable GSI conditions](https://www.gsi.go.jp/kikakuchousei/kikakuchousei40182.html) |
| Cat roadkill | Regression | Tsukuba, Ibaraki | `cat.csv` | [Jingu et al. (2026), Figshare](https://doi.org/10.6084/m9.figshare.31580410); [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| AED installations | Regression | 11 wards of Tokyo | `aed.csv` | [Tokyo Open Data Catalog](https://catalog.data.metro.tokyo.lg.jp/search/?q=AED) and municipal datasets; CC BY or compatible terms (versions vary) |

The prediction workflow includes:

1. Assignment of geographic observations to 1-km mesh codes.
2. Integration of observation labels with spatial features.
3. Spatial block-based training and validation splitting.
4. Random Forest classification or regression.
5. Model evaluation and SHAP-based interpretation.
6. Visualization of prediction scores, counts, and residuals on maps.

For AED prediction, direct OSM-derived AED counts and their encompassing emergency-object count are excluded to reduce target leakage.

To use your own observations, prepare a CSV with the columns `lat` and `lon`, and configure the study area and prediction task in the notebook. If an example observation file is not supplied in the repository, obtain the data from the original provider and prepare it in the required format.

## Repository contents

| File or directory | Description |
| --- | --- |
| `mesh_database.py` | Spatial feature extraction and database construction |
| `mesh_prediction.py` | Observation matching, machine learning, interpretation, and map visualization |
| `common_data/` | Common source data used for database construction or mesh selection |
| `japan_mesh_features.csv` | Generated spatial feature database (downloaded or constructed through Colab) |

## License and attribution

- **Software:** Intended to be provided under the MIT License.
- **OpenStreetMap-derived data:** Subject to the Open Database License (ODbL) 1.0, including applicable attribution and share-alike requirements. © OpenStreetMap contributors.
- **Government and census data:** Subject to the respective original providers' terms of use.
- **Example observation datasets:** Subject to the source-specific licenses listed above.

The software license does not supersede the terms applicable to the original datasets. When using, modifying, or redistributing data, retain the original source attribution, applicable license notices, and information about modifications. Observe any applicable third-party rights and other restrictions.

## Citation

If you use this database or the accompanying notebooks in your research, please cite the following technical report and acknowledge the original data providers.

> Fukazawa, Y. (2026). *A Nationwide 1-km Mesh Spatial Feature Database for Geospatial Data Analysis in Japan*. Technical Report, Sophia University, Japan. https://github.com/fukazawa-lab/geo_features

```bibtex
@techreport{fukazawa2026geomesh,
  author      = {Fukazawa, Yusuke},
  title       = {A Nationwide 1-km Mesh Spatial Feature Database
                 for Geospatial Data Analysis in Japan},
  institution = {Sophia University},
  year        = {2026},
  month       = {December},
  url         = {https://github.com/fukazawa-lab/geo_features}
}
```

## Limitations and support

- The source datasets have different reference dates and may contain missing values, incomplete coverage, or mapping errors.
- Prediction scores characterize associations with recorded observations. They are not necessarily calibrated estimates of future risk, causal relationships, or optimal facility requirements.
- The materials may be used for coursework and individual research projects without prior consultation, subject to applicable licenses and terms.
- Users are expected to be able to configure, troubleshoot, and maintain their own analytical environments.
- The materials are provided as is, without warranty or guaranteed technical support. External services, data sources, and notebooks may change or become unavailable without prior notice.

Users are responsible for verifying the suitability of the data and methods for their intended applications.
