DIAGNOSIS_MAP = {
    "164865005": "Myocardial Infarction",
    "426783006": "Sinus Rhythm",
    "164896001": "Ventricular Fibrillation",
    "53741008": "Coronary Arteriosclerosis",
    "6374002": "Bundle Branch Block",
    "698247007": "Cardiac Arrhythmia",
    "164889003": "Atrial Fibrillation",
    "266249003": "Ventricular Hypertrophy",
    "84114007": "Heart Failure",
    "368009": "Heart Disorder",
    "204384007": "Congenital Incomplete AV Block",
    "74390002": "Wolff Parkinson White Pattern",
    "314208002": "Other Cardiac Diagnosis",
    "164895002": "Ventricular Tachycardia",
    "164890007": "Atrial Flutter",
    "282825002": "Paroxysmal Atrial Fibrillation",
    "427084000": "Sinus Tachycardia",
}


def get_diagnosis_name(code):
    code = str(code).strip()
    return DIAGNOSIS_MAP.get(code, f"Unknown_{code}")