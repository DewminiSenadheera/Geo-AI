
from pathlib import Path
import json

import folium
import numpy as np
import pandas as pd
import rasterio
import streamlit as st

from folium.raster_layers import ImageOverlay
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, geometry_window
from streamlit_folium import st_folium


# ==================================================
# PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
DITWAH = RAW / "unesco_ditwah"

FLOOD_PATH = DITWAH / "flood_raster.tif"
LANDSLIDE_PATH = DITWAH / "landslide_raster.tif"
# Original boundaries for accurate district statistics.
DISTRICT_PATH = RAW / "sri_lanka_districts.geojson"
# Simplified boundaries only for fast map rendering.
DISPLAY_DISTRICT_PATH = RAW / "sri_lanka_districts_simplified.geojson"


# ==================================================
# PAGE SETTINGS
# ==================================================

st.set_page_config(
    page_title="GeoAI Sri Lanka",
    page_icon="🌏",
    layout="wide",
)

# ==================================================
# PROFESSIONAL UI THEME
# ==================================================

st.markdown(
    """
    <style>
    .stApp {
        background: #f4f7fb;
        color: #17243a;
    }
    [data-testid="stSidebar"] {
        background: #eaf0f7;
        border-right: 1px solid #d7e1ed;
    }
    [data-testid="stHeader"] {
        background: rgba(244, 247, 251, 0.92);
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }
    h1, h2, h3 {
        color: #12243d;
        letter-spacing: -0.025em;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dce5ef;
        border-left: 4px solid #08a6c8;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 3px 12px rgba(20, 45, 75, 0.05);
    }
    [data-testid="stMetricLabel"] {
        color: #53657b;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #102a43;
        font-weight: 700;
    }
    div[data-testid="stDataFrame"] {
        background: #ffffff;
        border: 1px solid #dce5ef;
        border-radius: 10px;
        padding: 4px;
    }
    div[data-testid="stAlert"] {
        border-radius: 10px;
    }
    div[data-testid="stButton"] button,
    div[data-testid="stDownloadButton"] button {
        border-radius: 9px;
        border: 1px solid #078eae;
        font-weight: 600;
    }
    hr {
        border-color: #d9e3ee;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div style="
        background: linear-gradient(115deg, #102a43 0%, #155e75 58%, #078eae 100%);
        padding: 28px 32px;
        border-radius: 18px;
        margin: 4px 0 22px 0;
        box-shadow: 0 8px 24px rgba(16, 42, 67, 0.14);
    ">
        <div style="font-size: 13px; letter-spacing: 2px; color: #b8e8f2;
                    font-weight: 700; margin-bottom: 8px;">
            GEOSPATIAL INTELLIGENCE PLATFORM
        </div>
        <div style="font-size: 34px; line-height: 1.2; color: #ffffff;
                    font-weight: 800;">
            🌏 GeoAI – Sri Lanka
        </div>
        <div style="font-size: 15px; color: #e2f5f8; margin-top: 9px;">
            Flood &amp; Landslide Research Prototype
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ==================================================
# LOCATION DATABASE
# ==================================================

LOCATION_COORDS = {
    "Colombo": [6.9271, 79.8612],
    "Kandy": [7.2906, 80.6337],
    "Galle": [6.0535, 80.2210],
    "Jaffna": [9.6615, 80.0255],
    "Matara": [5.9549, 80.5550],
    "Anuradhapura": [8.3114, 80.4037],
    "Trincomalee": [8.5874, 81.2152],
    "Batticaloa": [7.7310, 81.6747],
    "Badulla": [6.9934, 81.0550],
    "Ratnapura": [6.7056, 80.3847],
    "Nuwara Eliya": [6.9497, 80.7891],
    "Kurunegala": [7.4863, 80.3623],
    "Puttalam": [8.0362, 79.8283],
    "Negombo": [7.2083, 79.8358],
    "Hambantota": [6.1241, 81.1185],
    "Vavuniya": [8.7514, 80.4971],
    "Kilinochchi": [9.3803, 80.3770],
    "Monaragala": [6.8728, 81.3507],
    "Ampara": [7.2975, 81.6820],
    "Polonnaruwa": [7.9403, 81.0188],
}


# ==================================================
# RASTER STATISTICS
# ==================================================

@st.cache_data(show_spinner="Processing original raster data...")
def calculate_raster_stats(file_path, modified_time):

    path = Path(file_path)

    if not path.exists():
        return None

    try:

        with rasterio.open(path) as src:

            if src.crs is None or src.crs.to_epsg() != 4326:
                return None

            mapped_pixels = 0
            valid_pixels = 0
            unique_values = set()

            for _, window in src.block_windows(1):

                block = src.read(
                    1,
                    window=window,
                    masked=True
                )

                data = np.asarray(block.data)
                mask = np.ma.getmaskarray(block)

                valid_data = data[~mask]

                if valid_data.size == 0:
                    continue

                valid_pixels += int(valid_data.size)

                mapped_pixels += int(
                    np.count_nonzero(valid_data == 1)
                )

                unique_values.update(
                    np.unique(valid_data).tolist()
                )

            return {

                "pixels": mapped_pixels,
                "valid_pixels": valid_pixels,

                "values": sorted(
                    unique_values,
                    key=float
                )[:20],

                "crs": str(src.crs),
                "nodata": src.nodata,
                "width": src.width,
                "height": src.height,
                "resolution": {
                    "x": abs(float(src.res[0])),
                    "y": abs(float(src.res[1])),
                },

                "bounds": {
                    "left": src.bounds.left,
                    "right": src.bounds.right,
                    "bottom": src.bounds.bottom,
                    "top": src.bounds.top
                }

            }

    except Exception as exc:

        st.error(f"Could not read raster statistics: {exc}")
        return None


def get_raster_stats(path):

    if not path.exists():
        return None

    return calculate_raster_stats(
        str(path),
        path.stat().st_mtime
    )



@st.cache_data(show_spinner="Calculating district-wise mapped pixels...")
def calculate_district_hazard_stats(
    district_file_path,
    district_modified_time,
    flood_file_path,
    flood_modified_time,
    landslide_file_path,
    landslide_modified_time
):
    """Count mapped value-1 pixels inside each district polygon."""
    district_path = Path(district_file_path)
    results = {}

    with district_path.open("r", encoding="utf-8") as f:
        geojson = json.load(f)

    features = geojson.get("features", [])

    for raster_name, raster_file in [
        ("Flood", Path(flood_file_path)),
        ("Landslide", Path(landslide_file_path))
    ]:
        results[raster_name] = {}

        if not raster_file.exists():
            continue

        with rasterio.open(raster_file) as src:
            if src.crs is None or src.crs.to_epsg() != 4326:
                continue

            for feature in features:
                props = feature.get("properties", {})
                district_name = props.get("district_name", "Unknown")
                geom = feature.get("geometry")

                if not geom:
                    results[raster_name][district_name] = 0
                    continue

                try:
                    window = geometry_window(src, [geom])
                    data = src.read(1, window=window, masked=True)
                    inside = geometry_mask(
                        [geom],
                        out_shape=data.shape,
                        transform=src.window_transform(window),
                        invert=True,
                        all_touched=False
                    )
                    valid = ~np.ma.getmaskarray(data)
                    mapped = valid & inside & (np.asarray(data.data) == 1)
                    results[raster_name][district_name] = int(
                        np.count_nonzero(mapped)
                    )
                except Exception:
                    # A district outside a raster's extent has zero mapped
                    # pixels in that raster, not a confirmed safe status.
                    results[raster_name][district_name] = 0

    return results


@st.cache_data(show_spinner="Loading Sri Lanka district boundaries...")
def load_district_boundaries(file_path, modified_time):
    path = Path(file_path)
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("type") != "FeatureCollection":
            return None
        return data
    except Exception as exc:
        st.error(f"Could not read district boundary GeoJSON: {exc}")
        return None


district_data = (
    load_district_boundaries(str(DISTRICT_PATH), DISTRICT_PATH.stat().st_mtime)
    if DISTRICT_PATH.exists()
    else None
)
district_display_data = (
    load_district_boundaries(
        str(DISPLAY_DISTRICT_PATH),
        DISPLAY_DISTRICT_PATH.stat().st_mtime
    )
    if DISPLAY_DISTRICT_PATH.exists()
    else district_data
)

district_count = len(district_data.get("features", [])) if district_data else 0


flood_stats = get_raster_stats(FLOOD_PATH)
landslide_stats = get_raster_stats(LANDSLIDE_PATH)


# ==================================================
# DISPLAY ENHANCEMENT
# ==================================================

def enlarge_display_pixels(mask):

    padded = np.pad(
        mask.astype(bool),
        1,
        mode="constant",
        constant_values=False
    )

    enlarged = np.zeros_like(mask, dtype=bool)

    for row in range(3):

        for col in range(3):

            enlarged |= padded[
                row:row + mask.shape[0],
                col:col + mask.shape[1]
            ]

    return enlarged


# ==================================================
# RASTER MAP DISPLAY
# ==================================================

def add_raster_layer(map_object, raster_path, layer_name, color):

    if not raster_path.exists():

        st.error(f"Raster file not found: {raster_path}")
        return None

    try:

        with rasterio.open(raster_path) as src:

            max_dimension = 1800

            scale = min(
                1.0,
                max_dimension / max(src.width, src.height)
            )

            new_width = max(1, int(src.width * scale))
            new_height = max(1, int(src.height * scale))

            raster = src.read(
                1,
                out_shape=(new_height, new_width),
                resampling=Resampling.nearest,
                masked=True
            )

            data = np.asarray(raster.data)
            nodata_mask = np.ma.getmaskarray(raster)

            original_mask = (
                (~nodata_mask) & (data == 1)
            )

            if "landslide" in layer_name.lower():

                display_mask = enlarge_display_pixels(
                    original_mask
                )

            else:

                display_mask = original_mask

            rgba = np.zeros(
                (new_height, new_width, 4),
                dtype=np.uint8
            )

            rgba[display_mask, 0] = color[0]
            rgba[display_mask, 1] = color[1]
            rgba[display_mask, 2] = color[2]
            rgba[display_mask, 3] = 230

            bounds = [
                [src.bounds.bottom, src.bounds.left],
                [src.bounds.top, src.bounds.right]
            ]

            ImageOverlay(
                image=rgba,
                bounds=bounds,
                name=layer_name,
                opacity=1.0,
                interactive=True,
                cross_origin=False,
                zindex=10
            ).add_to(map_object)

            return bounds

    except Exception as exc:

        st.error(f"Raster display error: {exc}")
        return None


# ==================================================
# SIDEBAR CONTROLS
# ==================================================

with st.sidebar:

    st.write("Study Area: Sri Lanka")

    selected_location = st.selectbox(
        "Search Location",
        ["Sri Lanka (Default)"] + list(LOCATION_COORDS.keys()),
        key="selected_location"
    )

    st.divider()

    layer = st.selectbox(
        "Select Map Layer",
        [
            "Base map",
            "UNESCO Ditwah flood raster",
            "UNESCO Ditwah landslide raster",
            "World Bank historical flood data"
        ],
        key="selected_hazard_layer"
    )

    district_names = sorted(
        feature.get("properties", {}).get("district_name", "Unknown")
        for feature in (district_data or {}).get("features", [])
    )

    selected_district = st.selectbox(
        "Select District for Analysis",
        ["All Districts"] + district_names,
        key="selected_district"
    )

    st.info(
        "Ditwah data represents preliminary "
        "event-related satellite mapping, not live forecasts."
    )


# ==================================================
# DASHBOARD HEADER
# ==================================================

st.divider()

st.subheader("📊 GeoAI Analytics Overview")


# ==================================================
# KEY METRICS
# ==================================================

flood_count = (
    flood_stats["pixels"]
    if flood_stats else 0
)

landslide_count = (
    landslide_stats["pixels"]
    if landslide_stats else 0
)

k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "Mapped Flood Pixels",
    f"{flood_count:,}" if flood_stats else "Unavailable"
)

k2.metric(
    "Mapped Landslide Pixels",
    f"{landslide_count:,}" if landslide_stats else "Unavailable"
)

k3.metric(
    "Searchable Locations",
    "20"
)

k4.metric(
    "ML Model Status",
    " Ready"
)


# ==================================================
# HAZARD COMPARISON
# ==================================================

st.divider()

st.subheader("📈 Hazard Data Comparison")

if flood_stats is not None and landslide_stats is not None:

    comparison_df = pd.DataFrame({

        "Hazard": [
            "Flood",
            "Landslide"
        ],

        "Mapped Pixels": [
            flood_count,
            landslide_count
        ]

    }).set_index("Hazard")

    st.bar_chart(
        comparison_df,
        y="Mapped Pixels"
    )

    st.caption(
        "Comparison of mapped value-1 raster pixels. "
        "Pixel counts are not hazard severity scores."
    )

else:

    st.warning(
        "Both raster datasets are required "
        "for the comparison chart."
    )


# ==================================================
# RASTER DATA SUMMARY
# ==================================================

st.divider()

st.subheader("🗂️ Raster Data Summary")

summary_rows = []

for name, stats in [
    ("Flood", flood_stats),
    ("Landslide", landslide_stats)
]:

    if stats is not None:

        summary_rows.append({

            "Hazard": name,
            "Mapped Pixels": f'{stats["pixels"]:,}',
            "Valid Pixels": f'{stats["valid_pixels"]:,}',
            "CRS": stats["crs"],

            "Dimensions": (
                f'{stats["width"]:,} × '
                f'{stats["height"]:,}'
            ),

            "NoData": str(stats["nodata"])

        })


if summary_rows:

    st.dataframe(
        pd.DataFrame(summary_rows),
        width="stretch",
        hide_index=True
    )

else:

    st.warning("No raster statistics available.")


# ==================================================
# INTERACTIVE HAZARD MAP
# ==================================================

st.divider()

st.subheader("🗺️ Interactive Hazard Map")

if district_data is not None:
    st.success(
        f"District boundary layer loaded: {district_count} district features. "
        "Hover over a district to view its district and province names."
    )

m = folium.Map(
    location=[7.8731, 80.7718],
    zoom_start=7,
    tiles="OpenStreetMap",
    control_scale=True
)

# Always show district boundaries as a reference layer.
# The boundary file is the GeoJSON validated in the project data folder.
if district_display_data is not None:
    folium.GeoJson(
        data=district_display_data,
        name="Sri Lanka District Boundaries",
        style_function=lambda feature: {
            "color": (
                "#00E5FF"
                if selected_district != "All Districts"
                and feature.get("properties", {}).get("district_name") == selected_district
                else "#F5D547"
            ),
            "weight": (
                3.0
                if selected_district != "All Districts"
                and feature.get("properties", {}).get("district_name") == selected_district
                else 1.2
            ),
            "opacity": 0.98,
            "fillColor": "#00B8D9",
            "fillOpacity": (
                0.18
                if selected_district != "All Districts"
                and feature.get("properties", {}).get("district_name") == selected_district
                else 0.0
            )
        },
        highlight_function=lambda feature: {
            "color": "#00E5FF",
            "weight": 2.5,
            "opacity": 1.0,
            "fillOpacity": 0.05
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["district_name", "province_name"],
            aliases=["District:", "Province:"],
            sticky=True
        ),
        show=True
    ).add_to(m)
else:
    st.warning(
        "District boundary file not found or could not be read. "
        f"Expected: {DISTRICT_PATH}"
    )

for city in ["Colombo", "Kandy", "Galle"]:

    folium.Marker(
        LOCATION_COORDS[city],
        tooltip=city,
        popup=city
    ).add_to(m)


selected_bounds = None
selected_stats = None

# Only the selected raster is added to the map.

if layer == "UNESCO Ditwah flood raster":

    selected_stats = flood_stats

    selected_bounds = add_raster_layer(
        m,
        FLOOD_PATH,
        "Ditwah Flood Mapping",
        (0, 100, 255)
    )

elif layer == "UNESCO Ditwah landslide raster":

    selected_stats = landslide_stats

    selected_bounds = add_raster_layer(
        m,
        LANDSLIDE_PATH,
        "Ditwah Landslide Mapping",
        (255, 70, 0)
    )

elif layer == "World Bank historical flood data":

    st.warning(
        "World Bank historical flood data "
        "has not been downloaded yet."
    )

else:

    st.info(
        "Showing Sri Lanka base map. "
        "No hazard raster is added."
    )


# ==================================================
# LOCATION ZOOM
# ==================================================

if selected_location != "Sri Lanka (Default)":

    lat, lon = LOCATION_COORDS[selected_location]

    m.fit_bounds([
        [lat - 0.025, lon - 0.025],
        [lat + 0.025, lon + 0.025]
    ])

    folium.Marker(
        [lat, lon],
        tooltip=selected_location,
        popup=f"Selected Location: {selected_location}",
        icon=folium.Icon(
            color="red",
            icon="map-marker"
        )
    ).add_to(m)

elif selected_bounds is not None:

    m.fit_bounds(selected_bounds)


folium.LayerControl(
    collapsed=False
).add_to(m)


st_folium(
    m,
    width=None,
    height=650,
    returned_objects=[],
    key=f"geoai-map-{layer}-{selected_location}-{selected_district}"
)


# ==================================================
# MAP LEGEND
# ==================================================

st.subheader("Map Legend")

if layer == "UNESCO Ditwah flood raster":

    st.markdown("🔵 **Blue:** Mapped flood pixels")

elif layer == "UNESCO Ditwah landslide raster":

    st.markdown("🟠 **Orange:** Mapped landslide pixels")

else:

    st.markdown("⚪ **Base map:** No hazard overlay selected")


st.caption(
    "Only mapped value-1 pixels are displayed. "
    "NoData pixels must not be interpreted as safe areas."
)


# ==================================================
# LOCATION COVERAGE ANALYSIS
# ==================================================

st.divider()

st.subheader("📍 Spatial Coverage Analysis")

coverage_rows = []

for city, coordinates in LOCATION_COORDS.items():

    lat, lon = coordinates

    flood_covered = False
    landslide_covered = False

    if flood_stats is not None:

        b = flood_stats["bounds"]

        flood_covered = (
            b["left"] <= lon <= b["right"]
            and b["bottom"] <= lat <= b["top"]
        )

    if landslide_stats is not None:

        b = landslide_stats["bounds"]

        landslide_covered = (
            b["left"] <= lon <= b["right"]
            and b["bottom"] <= lat <= b["top"]
        )

    coverage_rows.append({

        "Location": city,

        "Flood Raster Coverage": (
            "Inside extent" if flood_covered
            else "Outside extent"
            if flood_stats is not None
            else "Unavailable"
        ),

        "Landslide Raster Coverage": (
            "Inside extent" if landslide_covered
            else "Outside extent"
            if landslide_stats is not None
            else "Unavailable"
        )

    })


coverage_df = pd.DataFrame(coverage_rows)

st.dataframe(
    coverage_df,
    width="stretch",
    hide_index=True
)

st.caption(
    "Coverage indicates whether the city coordinate falls "
    "inside the raster's rectangular geographic extent. "
    "It does not confirm hazard presence or absence."
)


# ==================================================
# DISTRICT-WISE HAZARD ANALYSIS
# ==================================================

st.divider()
st.subheader("🏙️ District-wise Flood & Landslide Analysis")

if district_data is None or not DISTRICT_PATH.exists():
    st.warning(
        "The original district boundary GeoJSON is required for "
        "district-wise spatial statistics."
    )
else:
    district_hazard_stats = calculate_district_hazard_stats(
        str(DISTRICT_PATH),
        DISTRICT_PATH.stat().st_mtime,
        str(FLOOD_PATH),
        FLOOD_PATH.stat().st_mtime if FLOOD_PATH.exists() else 0,
        str(LANDSLIDE_PATH),
        LANDSLIDE_PATH.stat().st_mtime if LANDSLIDE_PATH.exists() else 0
    )

    district_rows = []
    for district_name in district_names:
        district_rows.append({
            "District": district_name,
            "Mapped Flood Pixels": district_hazard_stats.get("Flood", {}).get(district_name, 0),
            "Mapped Landslide Pixels": district_hazard_stats.get("Landslide", {}).get(district_name, 0)
        })

    district_df = pd.DataFrame(district_rows)

    # --------------------------------------------------
    # SPATIAL DATA VALIDATION SUMMARY
    # --------------------------------------------------
    st.markdown("**Spatial data validation summary**")

    validation_items = [
        ("Flood", "Mapped Flood Pixels", flood_stats),
        ("Landslide", "Mapped Landslide Pixels", landslide_stats),
    ]

    validation_columns = st.columns(2)

    for column, (hazard_name, district_column, raster_stats) in zip(
        validation_columns, validation_items
    ):
        with column:
            st.markdown(f"**{hazard_name} raster**")

            if raster_stats is None:
                st.warning(f"{hazard_name} raster statistics are unavailable.")
                continue

            raster_total = int(raster_stats["pixels"])
            district_total = int(district_df[district_column].sum())
            difference = raster_total - district_total

            st.metric("Raster-wide mapped pixels", f"{raster_total:,}")
            st.metric("Sum counted inside districts", f"{district_total:,}")
            st.metric("Pixels not allocated to district totals", f"{difference:,}")

            if difference < 0:
                st.error(
                    "District totals exceed the raster-wide total. "
                    "Check for overlapping polygons or counting differences."
                )
            elif difference == 0:
                st.success("District totals equal the raster-wide mapped total.")
            else:
                difference_pct = (difference / raster_total * 100) if raster_total else 0
                st.caption(
                    f"{difference_pct:.2f}% of raster-wide mapped pixels are not "
                    "included in the district sum. This can occur when pixel "
                    "centres fall outside district polygons."
                )

    st.caption(
        "This is a consistency check, not a hazard-risk assessment. "
        "NoData pixels are not classified as safe, and mapped pixel counts "
        "do not represent severity or affected population."
    )

    if selected_district == "All Districts":
        st.info(
            "Showing mapped value-1 pixel counts for all districts. "
            "Select one district in the sidebar for an individual summary."
        )

        flood_chart_df = (
            district_df[["District", "Mapped Flood Pixels"]]
            .set_index("District")
            .sort_values("Mapped Flood Pixels", ascending=False)
        )
        landslide_chart_df = (
            district_df[["District", "Mapped Landslide Pixels"]]
            .set_index("District")
            .sort_values("Mapped Landslide Pixels", ascending=False)
        )

        st.markdown("**Flood – district comparison**")
        st.bar_chart(flood_chart_df, y="Mapped Flood Pixels")

        st.markdown("**Landslide – district comparison**")
        st.bar_chart(landslide_chart_df, y="Mapped Landslide Pixels")

        left, right = st.columns(2)
        with left:
            st.markdown("**Top 5 districts – mapped flood pixels**")
            st.dataframe(
                flood_chart_df.head(5).reset_index(),
                width="stretch",
                hide_index=True
            )
        with right:
            st.markdown("**Top 5 districts – mapped landslide pixels**")
            st.dataframe(
                landslide_chart_df.head(5).reset_index(),
                width="stretch",
                hide_index=True
            )

        st.markdown("**All-district statistics**")
        st.dataframe(
            district_df.sort_values("District"),
            width="stretch",
            hide_index=True
        )
    else:
        selected_row = district_df[
            district_df["District"] == selected_district
        ]
        if not selected_row.empty:
            row = selected_row.iloc[0]
            st.write(f"**Selected District:** {selected_district}")
            a, b = st.columns(2)
            a.metric("Mapped Flood Pixels", f'{int(row["Mapped Flood Pixels"]):,}')
            b.metric("Mapped Landslide Pixels", f'{int(row["Mapped Landslide Pixels"]):,}')
            st.dataframe(selected_row, width="stretch", hide_index=True)

        st.caption(
            "Choose 'All Districts' in the sidebar to view the complete "
            "district comparison charts and top-five tables."
        )

    csv_data = district_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="⬇️ Download District Analysis (CSV)",
        data=csv_data,
        file_name="geoai_sri_lanka_district_hazard_analysis.csv",
        mime="text/csv"
    )

    st.caption(
        "Counts are mapped value-1 raster pixels whose cell centres fall "
        "inside each original district polygon. They are not risk scores, "
        "severity estimates, affected-population counts, or forecasts. "
        "A zero count does not establish that a district is hazard-free."
    )


# ==================================================
# HAZARD INFORMATION PANEL
# ==================================================

st.divider()

st.subheader("🔎 Hazard Information Panel")

st.write("**Selected Location:**", selected_location)

st.write("**Selected Layer:**", layer)

if selected_stats is not None:

    if layer == "UNESCO Ditwah flood raster":

        st.info("🌊 Selected Hazard: Flood")

        st.metric(
            "Actual Mapped Flood Pixels",
            f'{selected_stats["pixels"]:,}'
        )

    else:

        st.warning("⛰️ Selected Hazard: Landslide")

        st.metric(
            "Actual Mapped Landslide Pixels",
            f'{selected_stats["pixels"]:,}'
        )

    geo = selected_stats["bounds"]

    if selected_location == "Sri Lanka (Default)":

        st.info(
            "Showing full raster extent. "
            "Select a city for a coordinate coverage check."
        )

    else:

        lat, lon = LOCATION_COORDS[selected_location]

        covered = (
            geo["left"] <= lon <= geo["right"]
            and geo["bottom"] <= lat <= geo["top"]
        )

        if covered:

            st.success(
                "Selected coordinate is inside raster extent."
            )

        else:

            st.warning(
                "Selected coordinate is outside raster extent. "
                "No hazard conclusion can be made for this location."
            )

    with st.expander("Technical Raster Information"):

        st.write("CRS:", selected_stats["crs"])

        st.write("NoData:", selected_stats["nodata"])

        st.write("Raster Values:", selected_stats["values"])

        st.write(
            "Raster Dimensions:",
            f'{selected_stats["width"]:,} × '
            f'{selected_stats["height"]:,}'
        )

elif layer == "World Bank historical flood data":

    st.info("Historical flood data is not connected yet.")

else:

    st.info(
        "Select a UNESCO hazard raster "
        "to view its statistics."
    )


# ==================================================
# DATA INVENTORY
# ==================================================

st.divider()

st.subheader("📁 Data Inventory")

rows = []

for p in RAW.rglob("*") if RAW.exists() else []:

    if p.is_file() and not p.name.endswith(".part"):

        rows.append({

            "File": str(p.relative_to(ROOT)),

            "Size (MB)": round(
                p.stat().st_size / 1024 / 1024,
                2
            )

        })


if rows:

    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True
    )

else:

    st.info("No downloaded datasets detected.")


# ==================================================
# DATA QUALITY & METADATA
# ==================================================

st.divider()
st.subheader("🧾 Data Quality & Metadata")

st.markdown(
    "Technical metadata read directly from the raster files currently "
    "loaded by this research prototype."
)

metadata_rows = []

for hazard_name, raster_path, stats in [
    ("Flood", FLOOD_PATH, flood_stats),
    ("Landslide", LANDSLIDE_PATH, landslide_stats),
]:
    if stats is None:
        metadata_rows.append({
            "Dataset": hazard_name,
            "File": raster_path.name,
            "Status": "Unavailable",
            "CRS": "—",
            "Dimensions (columns × rows)": "—",
            "Pixel size (degrees)": "—",
            "NoData": "—",
            "Mapped value": "—",
        })
        continue

    resolution = stats.get("resolution", {})
    metadata_rows.append({
        "Dataset": hazard_name,
        "File": raster_path.name,
        "Status": "Loaded",
        "CRS": stats["crs"],
        "Dimensions (columns × rows)": (
            f'{stats["width"]:,} × {stats["height"]:,}'
        ),
        "Pixel size (degrees)": (
            f'{resolution.get("x", float("nan")):.8f} × '
            f'{resolution.get("y", float("nan")):.8f}'
        ),
        "NoData": str(stats["nodata"]),
        "Mapped value": "1",
    })

st.dataframe(
    pd.DataFrame(metadata_rows),
    width="stretch",
    hide_index=True,
)

with st.expander("Dataset sources and interpretation"):
    st.markdown(
        """
        **Flood and landslide rasters**
        - Files: `flood_raster.tif` and `landslide_raster.tif`
        - Dataset context: UNESCO Ditwah preliminary event-related mapping.
        - CRS, dimensions, pixel size and NoData values above are read from
          the raster files at runtime.
        - In the current analysis, valid cells with value `1` are counted
          as mapped pixels; NoData cells are excluded.

        **District boundaries**
        - File used for statistics: `sri_lanka_districts.geojson`
        - File used for map display: `sri_lanka_districts_simplified.geojson`
        - District boundary data was obtained from the Sri Lanka NSDI service.
        - The original boundary file is retained for district calculations;
          the simplified file is used only to improve map rendering.

        **Important metadata limitation**
        - The current raster files do not provide verified acquisition dates,
          processing-version details or a complete per-pixel accuracy statement
          through the metadata fields displayed here. These details should not
          be assumed.
        """
    )

st.caption(
    "Metadata describes the supplied files and current processing rules. "
    "It does not establish that the mapped data is complete or suitable "
    "for operational hazard decisions."
)




# ==================================================
# ADVANCED ANALYTICS & DATA EXPORTS
# ==================================================

st.divider()
st.subheader("📊 Advanced Analytics")

if district_data is not None and "district_df" in locals() and not district_df.empty:
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Top 10 districts – mapped flood pixels**")
        top_flood = district_df.nlargest(10, "Mapped Flood Pixels").sort_values(
            "Mapped Flood Pixels", ascending=True
        )
        st.bar_chart(
            top_flood.set_index("District")[["Mapped Flood Pixels"]],
            horizontal=True,
        )

    with chart_col2:
        st.markdown("**Top 10 districts – mapped landslide pixels**")
        top_landslide = district_df.nlargest(
            10, "Mapped Landslide Pixels"
        ).sort_values("Mapped Landslide Pixels", ascending=True)
        st.bar_chart(
            top_landslide.set_index("District")[["Mapped Landslide Pixels"]],
            horizontal=True,
        )

    st.caption(
        "These rankings compare mapped value-1 pixel counts only. "
        "They are not rankings of hazard severity, risk or population impact."
    )
else:
    st.info("District analytics will appear when the original district boundary file is available.")


# ==================================================
# DOWNLOAD CENTRE
# ==================================================

st.divider()
st.subheader("⬇️ Research Data Download Centre")

raster_summary_rows = []
for hazard_name, stats in [
    ("Flood", flood_stats),
    ("Landslide", landslide_stats),
]:
    if stats is not None:
        raster_summary_rows.append({
            "Dataset": hazard_name,
            "Mapped_Pixels_Value_1": int(stats["pixels"]),
            "Valid_Pixels": int(stats["valid_pixels"]),
            "CRS": stats["crs"],
            "Width_Columns": int(stats["width"]),
            "Height_Rows": int(stats["height"]),
            "Pixel_Size_X_Degrees": stats["resolution"]["x"],
            "Pixel_Size_Y_Degrees": stats["resolution"]["y"],
            "NoData": stats["nodata"],
        })

raster_summary_df = pd.DataFrame(raster_summary_rows)
metadata_export_df = pd.DataFrame(metadata_rows)

download_col1, download_col2, download_col3 = st.columns(3)

with download_col1:
    if not raster_summary_df.empty:
        st.download_button(
            "Download Raster Summary (CSV)",
            data=raster_summary_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="geoai_raster_summary.csv",
            mime="text/csv",
            key="download_raster_summary",
        )

with download_col2:
    st.download_button(
        "Download Metadata (CSV)",
        data=metadata_export_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="geoai_dataset_metadata.csv",
        mime="text/csv",
        key="download_metadata",
    )

with download_col3:
    inventory_df = pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["File", "Size (MB)"]
    )
    st.download_button(
        "Download Data Inventory (CSV)",
        data=inventory_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="geoai_data_inventory.csv",
        mime="text/csv",
        key="download_inventory",
    )

st.caption(
    "Downloads contain summary tables and metadata. Original raster and boundary "
    "files remain in the project data folder and are not copied into these CSV exports."
)


# ==================================================
# PDF RESEARCH REPORT EXPORT
# ==================================================

st.divider()
st.subheader("📄 Research Report Export")

st.write(
    "Generate a concise PDF summary of the currently available raster statistics, "
    "district analysis and data-quality notes."
)

def build_research_pdf(district_report_df=None):
    """Create a PDF report in memory. Requires the reportlab package."""
    from io import BytesIO
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    )

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="GeoAI Sri Lanka Research Summary",
        author="GeoAI Sri Lanka Research Prototype",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="SmallNote",
        parent=styles["BodyText"],
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#526174"),
    ))
    story = [
        Paragraph("GeoAI – Sri Lanka", styles["Title"]),
        Paragraph("Flood &amp; Landslide Research Prototype", styles["Heading2"]),
        Spacer(1, 5 * mm),
        Paragraph("Research data summary", styles["Heading1"]),
        Paragraph(
            "This report summarises the datasets and calculations currently "
            "available in the GeoAI Sri Lanka research prototype.",
            styles["BodyText"],
        ),
        Spacer(1, 4 * mm),
    ]

    raster_table = [["Dataset", "Mapped value-1 pixels", "Valid pixels", "CRS"]]
    for name, stats in [("Flood", flood_stats), ("Landslide", landslide_stats)]:
        if stats is not None:
            raster_table.append([
                name,
                f'{stats["pixels"]:,}',
                f'{stats["valid_pixels"]:,}',
                stats["crs"],
            ])
        else:
            raster_table.append([name, "Unavailable", "Unavailable", "—"])

    table = Table(raster_table, repeatRows=1, colWidths=[32*mm, 48*mm, 40*mm, 35*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12324A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C8D4E0")),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.extend([table, Spacer(1, 5 * mm)])

    story.append(Paragraph("District analysis", styles["Heading1"]))
    if district_report_df is not None and not district_report_df.empty:
        district_table = [["District", "Flood pixels", "Landslide pixels"]]
        for _, row in district_report_df.sort_values("District").iterrows():
            district_table.append([
                str(row["District"]),
                f'{int(row["Mapped Flood Pixels"]):,}',
                f'{int(row["Mapped Landslide Pixels"]):,}',
            ])
        district_report_table = Table(
            district_table,
            repeatRows=1,
            colWidths=[65*mm, 45*mm, 45*mm],
        )
        district_report_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12324A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C8D4E0")),
            ("PADDING", (0, 0), (-1, -1), 4),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ]))
        story.append(district_report_table)
    else:
        story.append(Paragraph(
            "District analysis is unavailable because the required boundary data "
            "or district statistics are not loaded.",
            styles["BodyText"],
        ))

    story.extend([
        Spacer(1, 5 * mm),
        Paragraph("Data sources and interpretation", styles["Heading1"]),
        Paragraph(
            "Flood and landslide rasters: UNESCO Ditwah preliminary event-related "
            "mapping. District boundaries: Sri Lanka NSDI service. Valid raster "
            "cells with value 1 are counted as mapped pixels; NoData cells are "
            "excluded. District counts use raster-cell centres falling inside "
            "the original district polygons.",
            styles["BodyText"],
        ),
        Spacer(1, 3 * mm),
        Paragraph("Limitations", styles["Heading1"]),
        Paragraph(
            "This prototype does not contain a trained or validated machine-learning "
            "prediction model. Mapped pixel counts are not hazard severity scores, "
            "risk estimates or affected-population counts. NoData pixels must not "
            "be interpreted as safe. The available metadata does not establish "
            "verified acquisition dates, processing-version details or complete "
            "per-pixel accuracy. This report is for academic research and is not "
            "for emergency decision-making.",
            styles["BodyText"],
        ),
        Spacer(1, 5 * mm),
        Paragraph(
            "Generated by GeoAI – Sri Lanka | GIS + Remote Sensing + Machine Learning",
            styles["SmallNote"],
        ),
    ])

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


try:
    from reportlab.lib.pagesizes import A4 as _reportlab_check
    pdf_ready = True
except ImportError:
    pdf_ready = False

if pdf_ready:
    try:
        pdf_bytes = build_research_pdf(
            district_df if "district_df" in locals() else None
        )
        st.download_button(
            "⬇️ Download GeoAI Research Report (PDF)",
            data=pdf_bytes,
            file_name="geoai_sri_lanka_research_report.pdf",
            mime="application/pdf",
            key="download_research_pdf",
        )
    except Exception as pdf_error:
        st.error(f"PDF report could not be generated: {pdf_error}")
else:
    st.warning(
        "PDF export needs ReportLab. Install it in the project environment "
        "with: pip install reportlab"
    )

st.caption(
    "The PDF is a summary of currently loaded project data; it is not an "
    "independent scientific validation or an operational hazard report."
)


# ==================================================
# RESEARCH INTEGRITY
# ==================================================

st.divider()

st.subheader("🔬 Research Integrity")

st.markdown("""
- This interface does not claim a trained or validated prediction model.
- Ditwah satellite assessments represent event-related evidence.
- These preliminary raster layers do not provide complete nationwide hazard labels.
- NoData pixels are not confirmed safe areas.
- Landslide display enhancement is visual only.
- Pixel counts are not hazard severity measurements.
- Geographic coverage does not confirm hazard presence.
- A real ML model requires suitable predictor layers, verified labels,
  defensible background samples and spatial validation.
""")

st.caption(
    "Academic research prototype only – "
    "not for emergency decision-making."
)

st.caption(
    "GeoAI – Sri Lanka | GIS + Remote Sensing + Machine Learning"
)
