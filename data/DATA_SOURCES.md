# Data source register

## A. UNESCO IHP-WINS – Ditwah event layers
Dataset: Cyclone Ditwah and Floods in Sri Lanka (November 2025)
DOI: https://doi.org/10.63253/hvu5r3bf
Landing page: https://ihp-wins.unesco.org/dataset/272b43ab-f629-4996-b85a-c4cb6a70f136

Files:
- srilanka_flood_4326_cog.tif
- srilanka_landslide_4326_cog.tif
- srilanka-november-2025.zip

Metadata warns: preliminary analysis; not field validated. Temporal extent: 2025-11-28 to 2025-12-05. Use as event mapping / exploratory comparison, not unquestioned ground truth.

## B. World Bank – Sri Lanka Historical Flood Mapping
https://datacatalog.worldbank.org/search/dataset/0038275/sri-lanka-historical-flood-mapping
Historical flood extent products for May 2003, Dec 2007, Nov-Dec 2008, May 2010, Dec 2014. Public; CC BY 4.0. Spatial coverage is subnational and event-dependent, not a complete national flood inventory. See individual product metadata and validation notes.

## C. DesInventar Sri Lanka
https://www.desinventar.lk/
UNDrr profile: https://desinventar-api.undrr.org/DesInventar/profiletab.jsp?continue=y&countrycode=lka
Published profile summary indicates records 1965–2020. The website's historic data/query export should be checked for record-level fields and download options before use. Do not scrape or assume all records are geocoded.

## D. ACCIMT landslide boundaries (access request)
https://www.accimt.ac.lk/advancing-climate-resilience-through-geospatial-researchlandslides-mapping-ditwah-cyclone-2025/
The Institute reports >4,000 Ditwah landslides mapped at 10 m from Sentinel-2. Dataset access requires request. The form states redistribution is prohibited and attribution is required. Request access directly; do not bundle or redistribute it.

## E. Rainfall
NASA GPM IMERG: https://gpm.nasa.gov/data/imerg
Retrospective rainfall predictor. Choose a product/run and temporal aggregation matching event windows; document resolution and latency.

## F. Elevation and land cover
Copernicus Data Space: https://dataspace.copernicus.eu/
Copernicus DEM product documentation: https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM
Sentinel-2: https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-2

## Modeling caution
A mapped flooded/landslide footprint is not automatically a complete occurrence inventory, and pixels outside a mapped footprint are not automatically safe/non-event samples. Use spatially and temporally defensible labels, independent spatial validation, and disclose limitations.
