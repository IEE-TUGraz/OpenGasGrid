"""Final GeoJSON schemas, with one section per exported layer.

Define the final public column names in COLUMNS. The RENAME dictionary maps
incoming source fields to these final names. When changing a public name, update
COLUMNS and the corresponding source field in RENAME.

Value calculations and unit handling remain in postprocessing.py, immediately
before these ordered columns are applied. A rename never converts a unit.
The geometry column is required by GeoPandas for every layer; do not remove it.
Pipeline diameter, length and pressure_upper, and compressor pressure and
rated_power, are read by later workflows. Renaming or changing their units also
requires updating those readers and the calculations in postprocessing.py.
"""

RENAME = {
    # PIPE: id, node_start and node_end are graph keys used by topology, updates and approximation. Keep these names stable.
    'PIPE': {
        "ID":              "id",
        "Name":            "name",
        "Start_Node":      "node_start",
        "End_Node":        "node_end",
        "Size":            "size",
        # actual source column names from the matched GeoJSON:
        "Diameter":        "diameter_mm",
        "Diameter_mm":     "diameter_mm",
        "diameter":        "diameter_mm",
        "diameter_mm":     "diameter_mm",
        "Length":          "length",
        "Length_km":       "length",     # in case already renamed
        "length_km":       "length",
        "Pressure":        "pressure_bar",
        "Pressure_bar":    "pressure_bar",
        "Pressure_min":    "pressure_min_bar",
        "pressure_upper":  "pressure_bar",
        "pressure_lower":  "pressure_min_bar",
        "pressure_bar":    "pressure_bar",
        "pressure_min_bar": "pressure_min_bar",
        "Bidirectional":   "bidirectional",
        "Bidirectional_%": "bidirectional",
        "Country_Start":   "country_start",
        "Country_End":     "country_end",
        "NUTS3_Start":     "nuts3_start",
        "NUTS3_End":       "nuts3_end",
        "StartYear1":      "year_start",
        "Start Year":      "year_start",    # in case already renamed
        "Operator":        "operator",
        "Source":          "element_provenance",
        "source":          "element_provenance",
        "diameter_source": "diameter_provenance",
        "pressure_source": "pressure_upper_provenance",
        "Link 1":          "source_url_1",
        "Link 2":          "source_url_2",
        "Link 3":          "source_url_3",
        "Source_URL_1":    "source_url_1",  # in case already renamed
        "Source_URL_2":    "source_url_2",
        "Source_URL_3":    "source_url_3",
    },
    # NODE: id is referenced by pipeline endpoints and point layers. Keep this name stable.
    'NODE': {
        "ID":           "id",
        "Country_Code": "country",
        "NUTS_3_ID":    "nuts3",
    },
    # COMP: id identifies compressor assets; pressure_upper feeds connected pipelines.
    'COMP': {
        "ID":              "id",
        "Name":            "name",
        "Driver":          "technology",
        "compressor_type": "station_type",
        "Direction":       "direction",
        "Country_Code":    "country",
        "NUTS_3_ID":       "nuts3",
        "Start Year":      "year_start",
        "Renewed Year":    "year_renewed",
        "Pressure_bar":    "pressure_upper",
        "Pressure":        "pressure_upper",
        "pressure":        "pressure_upper",
        "Fueltype":        "fueltype",  # gas, electricity or both
        "Operator":        "operator",
        "Source_URL_1":    "source_url_1",
        "Source_URL_2":    "source_url_2",
    },
    # STOR: node references nodes.id and is filled by nearest-node assignment.
    'STOR': {
        "Facility/Location":              "name",
        "Type":                           "technology",
        "Working gas\n(technical) TWh":   "working_gas",
        "Injection\ntechnical\nGWh/day":  "injection",
        "Withdrawal\ntechnical\nGWh/day": "withdrawal",
        "Country_Code":                   "country",
        "NUTS_3_ID":                      "nuts3",
        "Start-up\nyear":                 "year_start",
        "Closing year":                   "year_end",
        "Operator":                       "operator",
    },
    # PP: node references nodes.id and is filled by nearest-node assignment.
    'PP': {
        "Name":         "name",
        "Technology":   "technology",
        "Fueltype":     "fueltype",
        "Capacity":     "capacity",
        "Efficiency":   "efficiency",
        "Country_Code": "country",
        "NUTS_3_ID":    "nuts3",
        "DateIn":       "year_start",
        "DateOut":      "year_end",
    },
    # LNG: node references nodes.id and is filled by nearest-node assignment.
    'LNG': {
        "TerminalName":    "name",
        "FacilityType":    "purpose",
        "CapacityUnits":   "capacityUnits",
        "CapacityInBcm/y": "capacity",
        "CapacityinBcm/y": "capacity",    # GEM releases from 2026
        "Status":          "status",
        "Country_Code":    "country",
        "NUTS_3_ID":       "nuts3",
        "StartYear1":      "year_start",
        "ActualStartYear": "year_start",  # GEM releases from 2026
        "StopYear":        "year_end",
    },
}

PROVENANCE_LABELS = {
    "Global Energy Monitor": "GEM",
    "Open Street Map": "OSM",
    "OpenStreetMap": "OSM",
    "SciGRID INET": "INET",
    "SciGrid_gas": "INET",
    "SciGRID_gas": "INET",
    # Published labels (OUTPUT_PROVENANCE_LABELS) read back from a project.
    "ODRÉ": "France Distribution Reconstruction",
}

# Labels written to the published project files. The workflow keeps the
# internal labels; they are renamed only when a project is published.
OUTPUT_PROVENANCE_LABELS = {
    "France Distribution Reconstruction": "ODRÉ",
}

COLUMNS = {
    # PIPE: id, node_start and node_end are graph keys used by topology, updates and approximation. Keep these names stable.
    'PIPE': [
        "id", "node_start", "node_end", "name",
        "size",
        #"diameter_raw",
        "diameter", "length", "pressure_upper", "pressure_lower",
        "country_start", "country_end", "nuts3_start", "nuts3_end", "year_start", "year_end",
        "element_provenance", "diameter_provenance",
        "pressure_upper_provenance", "pressure_lower_provenance",
        "source_url_1", "source_url_2", "source_url_3","geometry",
    ],
    # NODE: id is referenced by pipeline endpoints and point layers. Keep this name stable.
    'NODE': ["id", "pressure_upper", "pressure_lower",
             "country", "nuts3",
             "pressure_upper_provenance", "pressure_lower_provenance", "geometry"
    ],
    # COMP: id identifies compressor assets; pressure_upper feeds connected pipelines.
    'COMP': [
        "id", "name", "station_type", "pressure_upper", "rated_power", "fueltype",
        "country", "nuts3", "year_start", "year_end",
        "element_provenance", "pressure_upper_provenance", "source_url_1", "source_url_2", "geometry",
    ],
    # COMP_LINE: compressor topology references must stay aligned with compressor and node IDs.
    'COMP_LINE': [
        "id", "node_start", "node_end",
        "country_start", "country_end", "nuts3_start", "nuts3_end",
        "year_start", "year_end",
        "geometry",
    ],
    # VALVE: pressure-split links reference their endpoint nodes.
    'VALVE': [
        "id", "node_start", "node_end",
        "country_start", "country_end", "nuts3_start", "nuts3_end",
        "year_start", "year_end",
        "geometry",
    ],
    # STOR: node references nodes.id and is filled by nearest-node assignment.
    'STOR': [
        "id", "node", "name", "technology", "working_gas", "injection", "withdrawal",
        "country", "nuts3", "year_start", "year_end",
        "element_provenance", "geometry",
    ],
    # PP: node references nodes.id and is filled by nearest-node assignment.
    'PP': [
        "id", "node", "name", "technology", "capacity", "efficiency",
        "country", "nuts3", "year_start", "year_end",
        "element_provenance", "geometry",
    ],
    # LNG: node references nodes.id and is filled by nearest-node assignment.
    'LNG': [
        "id", "node", "name", "purpose", "status", "capacity",
        "country", "nuts3", "year_start", "year_end",
        "element_provenance", "geometry",
    ],
    # PROD: node references nodes.id and is filled by nearest-node assignment.
    'PROD': [
        "id", "node", "name", "environment", "status", "capacity",
        "country", "nuts3", "year_start", "year_end",
        "element_provenance","geometry",
    ],
}
