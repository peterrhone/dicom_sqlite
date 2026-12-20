"""Language switch for the thesis figures and tables.

THESIS_LANG=en (default) or de selects the labels and the output folder
~/Nextcloud/Documents/Doktorarbeit_Kuhnt_AI/thesis_<lang>/figures.
German output uses a decimal comma.
"""
import os

LANG = os.environ.get("THESIS_LANG", "en").lower()
assert LANG in ("en", "de"), "THESIS_LANG must be en or de"
FIGROOT = os.path.expanduser(f"~/Nextcloud/Documents/Doktorarbeit_Kuhnt_AI/thesis_{LANG}/figures")

_DE = {
    "patients": "Patienten",
    "Test": "Test",
    "Axial slice, five sagittal planes": "Axiale Schicht, fünf Sagittalebenen",
    "Training (fit)": "Training (Anpassung)", "Internal validation": "Interne Validierung",
    "Hold-out test": "Hold-out-Test", "Patients": "Patienten",
    "Original": "Original", "Horizontal flip": "Horizontale Spiegelung", "Gaussian noise": "Gaußsches Rauschen",
    "Rotation + shear": "Rotation + Scherung", "Scaling": "Skalierung",
    "Training": "Training", 
    "2D U-Net": "2D-U-Net", "Rotation 8°": "Rotation 8°", "Shear + scaling": "Scherung + Skalierung",
    "Translation": "Verschiebung", "Brightness / contrast": "Helligkeit / Kontrast",
    "ground truth only (FN)": "nur Referenz (FN)", "prediction only (FP)": "nur Vorhersage (FP)",
    "overlap (TP)": "Überlappung (TP)", "Precision": "Präzision", "Recall": "Sensitivität",
    "largest boundary distance": "größter Randabstand", "95th percentile": "95. Perzentil",
    "boundary within τ": "Rand innerhalb τ", "boundary beyond τ": "Rand außerhalb τ",
    "Reference volume [ml]": "Referenzvolumen [ml]",
    "Organ volume per CBCT (787 CBCTs, 141 patients)": "Organvolumen pro CBCT (787 CBCTs, 141 Patienten)",
    "Bladder": "Harnblase", "Rectum": "Rektum",
    "all test patients": "alle Testpatienten", "without hip prosthesis": "ohne Hüftprothese",
    "nnU-Net 3D (all test patients)": "nnU-Net 3D (alle Testpatienten)",
    "Training patients (log scale)": "Trainingspatienten (logarithmische Skala)",
    "Mean DSC per CBCT": "Mittlerer DSC pro CBCT",
    "U-Net 2D": "U-Net 2D",
    "Dice similarity coefficient": "Dice-Koeffizient",
    "Segmentation accuracy per CBCT, five medial sagittal slices":
        "Segmentierungsgüte pro CBCT, fünf mediale sagittale Schichten",
    "Segmentation accuracy per CBCT, whole CBCT volume": "Segmentierungsgüte pro CBCT, gesamtes CBCT-Volumen",
    "Organ": "Organ", "Model": "Modell",
    "Hold-out test (26 patients)": "Hold-out-Test (26 Patienten)",
    "Unseen P133--P144": "Ungesehen P133--P144",
    "Test P001--P132 (18 patients)": "Test P001--P132 (18 Patienten)",
    "P133--P144 (12 patients)": "P133--P144 (12 Patienten)",
    "GPU (RTX 3090)": "GPU (RTX 3090)", "CPU (i9-14900K)": "CPU (i9-14900K)",
    "U-Net 2D, 5 slices": "U-Net 2D, 5 Schichten",
    "DSC on the internal validation patients": "DSC auf den internen Validierungspatienten",
    "Training loss": "Trainingsverlust",
    "bladder (validation DSC)": "Harnblase (Validierungs-DSC)", "rectum (validation DSC)": "Rektum (Validierungs-DSC)",
    "Without hip prosthesis": "Ohne Hüftendoprothese", "With hip prosthesis": "Mit Hüftendoprothese",
    "GPU (RTX 3090)": "GPU (RTX 3090)", "CPU (i9-14900K)": "CPU (i9-14900K)",
    "U-Net 2D, 5 slices": "U-Net 2D, 5 Schichten",
    "U-Net 2D, all 512 slices": "U-Net 2D, alle 512 Schichten",
    "nnU-Net 2D, no mirroring": "nnU-Net 2D, ohne Spiegelung",
    "nnU-Net 2D, with mirroring": "nnU-Net 2D, mit Spiegelung",
    "nnU-Net 3D, no mirroring": "nnU-Net 3D, ohne Spiegelung",
    "nnU-Net 3D, with mirroring": "nnU-Net 3D, mit Spiegelung",
    "Inference time per CBCT, bladder + rectum [s] (median, IQR; log scale)":
        "Inferenzzeit pro CBCT, Harnblase + Rektum [s] (Median, IQR; log. Skala)",
    "training loss": "Trainingsverlust", "internal validation loss": "interner Validierungsverlust",
    "selected epoch": "gewählte Epoche", "Epoch": "Epoche", "BCE + Dice loss": "BCE- + Dice-Verlust",
    "CBCT slice": "CBCT-Schicht", "Ground truth": "Referenzkontur", "Prediction": "Vorhersage",
    "ground truth": "Referenzkontur",
    "est_box": "Harnblase ≈ {e} ml\n(Referenz {g} ml)",
    "mock_title": "CBCT-Prüfung vor Bestrahlungsbeginn",
    "mock_warn": "WARNUNG: Harnblase zu gering gefüllt",
    "mock_body": "Geschätztes Blasenvolumen: {e} ml\nMedian dieses Patienten in früheren CBCTs: {m} ml\nTrinken und CBCT wiederholen erwägen.",
    "mock_note": "Konzept-Mock-up; Schwellenwert zur Veranschaulichung",
    "bladder (predicted)": "Harnblase (vorhergesagt)", "rectum (predicted)": "Rektum (vorhergesagt)",
    "95% prediction interval": "95-%-Vorhersageintervall", "95% confidence interval": "95-%-Konfidenzintervall",
    "fit (training patients)": "Anpassung (Trainingspatienten)", "training CBCTs": "Trainings-CBCTs",
    "test CBCTs": "Test-CBCTs",
    "(a) Input image": "(a) Eingabebild", "(b) 3×3 kernel": "(b) 3×3-Kern", "(c) Feature map": "(c) Merkmalskarte",
    "(d) Segmentation mask": "(d) Segmentierungsmaske", "sum of": "Summe der", "products": "Produkte",
    "slide kernel,\nmultiply and add": "Kern verschieben,\nmultiplizieren, addieren",
    "further layers,\ntraining": "weitere Schichten,\nTraining",
    "Fraction": "Fraktion", "bladder": "Harnblase", "rectum": "Rektum", "rectal gas": "Rektumgas",
    "Mean organ area on the five medial sagittal slices [cm²]":
        "Mittlere Organfläche auf den fünf medialen sagittalen Schichten [cm²]",
    "3D organ volume [ml]": "3D-Organvolumen [ml]",
    # table captions
    "cap_slices": "Segmentierungsmetriken auf den fünf medialen sagittalen Schichten pro CBCT "
                  "(Mittelwert $\\pm$ SD über die CBCTs; Distanzen in mm), 30 Testpatienten.",
    "cap_3d": "Segmentierungsmetriken von nnU-Net auf dem gesamten CBCT-Volumen (Mittelwert $\\pm$ SD über die "
              "CBCTs), 30 Testpatienten.",
    "cap_testsets": "DSC und HD95 auf den fünf medialen sagittalen Schichten pro CBCT "
                    "(Mittelwert $\\pm$ SD), getrennt nach Testdatensatz.",
    "cap_prosthesis": "DSC und HD95 auf fünf Schichten pro CBCT mit und ohne Hüftendoprothese "
                      "({n} Testpatienten mit Endoprothese).",
}
_EN = {
    "est_box": "Bladder ≈ {e} ml\n(reference {g} ml)",
    "mock_title": "CBCT check before beam-on",
    "mock_warn": "WARNING: bladder under-filled",
    "mock_body": "Estimated bladder volume: {e} ml\nPatient's median on earlier CBCTs: {m} ml\nConsider drinking and repeating the CBCT.",
    "mock_note": "Concept mock-up; threshold illustrative",
    "cap_slices": "Segmentation metrics on the five medial sagittal slices per CBCT "
                  "(mean $\\pm$ SD over CBCTs; distances in mm), 30 test patients.",
    "cap_3d": "Segmentation metrics of nnU-Net on the whole CBCT volume (mean $\\pm$ SD over CBCTs), "
              "30 test patients.",
    "cap_testsets": "DSC and HD95 on the five medial sagittal slices, per CBCT (mean $\\pm$ SD), split by test set.",
    "cap_prosthesis": "Five-slice DSC and HD95 per CBCT with and without hip endoprosthesis "
                      "({n} test patients with prosthesis).",
}


def tr(s):
    """Translate a label (English text or caption key) into the selected language."""
    if LANG == "de":
        return _DE.get(s, s)
    return _EN.get(s, s)


def num(s):
    """Decimal comma for German output (only for strings of formatted numbers)."""
    return s.replace(".", ",") if LANG == "de" else s


def setup_matplotlib():
    """Decimal comma on axis ticks for German figures."""
    if LANG == "de":
        import locale
        import matplotlib
        locale.setlocale(locale.LC_NUMERIC, "de_DE.UTF-8")
        matplotlib.rcParams["axes.formatter.use_locale"] = True
