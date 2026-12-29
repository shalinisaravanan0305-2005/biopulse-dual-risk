from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BASE_DIR / 'data' / 'raw'
DATA_INTERIM = BASE_DIR / 'data' / 'interim'
DATA_PROCESSED = BASE_DIR / 'data' / 'processed'
REPORTS_DIR = BASE_DIR / 'reports'

for d in (DATA_RAW, DATA_INTERIM, DATA_PROCESSED, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

DISTRICTS = {
    'Chennai': {'lat': 13.0827, 'lon': 80.2707, 'population': 7088000},
    'Coimbatore': {'lat': 11.0168, 'lon': 76.9558, 'population': 3458045},
    'Madurai': {'lat': 9.9252, 'lon': 78.1198, 'population': 3038252},
    'Tiruchirappalli': {'lat': 10.7905, 'lon': 78.7047, 'population': 2722290},
    'Salem': {'lat': 11.6643, 'lon': 78.1460, 'population': 3482056},
    'Tirunelveli': {'lat': 8.7139, 'lon': 77.7567, 'population': 1665253},
}

DISEASE_GROUPS = {
    'waterborne': {
        'examples': ['Acute Diarrhoeal Disease', 'Cholera'],
        'lags_weeks': [0, 1],
        'actions': [
            'Deploy ORS packets and IV fluids to primary health centres',
            'Distribute chlorine tablets & test drinking water sources',
            'Issue boil-water advisories for flood-affected wards',
        ],
    },
    'vector_borne': {
        'examples': ['Dengue', 'Malaria'],
        'lags_weeks': [2, 3, 4],
        'actions': [
            'Pre-position NS1/rapid malaria test kits and platelet stock',
            'Intensify larvicide & stagnant-water source reduction',
            'Schedule targeted fogging in high-density wards',
        ],
    },
}

WATCH_ZSCORE = 1.0
SURGE_ZSCORE = 2.0
