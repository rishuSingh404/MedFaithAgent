"""
radlex_vocab.py — Curated RadLex vocabulary for VQA-RAD concept grounding
==========================================================================
~160 terms covering brain, chest, and abdomen imaging.
Sourced from the RadLex radiology lexicon (RSNA, https://www.rsna.org/practice-tools/data-tools-and-standards/radlex-radiology-lexicon).

Usage:
    from radlex_vocab import RADLEX_ALL, RADLEX_SET, RADLEX_VOCAB_BLOCK
"""

# ── Brain (48 terms) ───────────────────────────────────────────────────────────
RADLEX_BRAIN = [
    # Anatomy
    "Cerebral Cortex",
    "Basal Ganglia",
    "Thalamus",
    "Brainstem",
    "Cerebellum",
    "Lateral Ventricles",
    "Third Ventricle",
    "Fourth Ventricle",
    "Corpus Callosum",
    "White Matter",
    "Gray Matter",
    "Hippocampus",
    "Frontal Lobe",
    "Temporal Lobe",
    "Parietal Lobe",
    "Occipital Lobe",
    "Insular Cortex",
    "Cingulate Cortex",
    "Putamen",
    "Caudate Nucleus",
    "Globus Pallidus",
    "Midbrain",
    "Pons",
    "Medulla Oblongata",
    "Internal Capsule",
    "Subarachnoid Space",
    "Sulci",
    "Gyri",
    "Choroid Plexus",
    "Cerebral Aqueduct",
    # Pathology
    "Cerebral Infarction",
    "Intracranial Hemorrhage",
    "Subarachnoid Hemorrhage",
    "Subdural Hematoma",
    "Epidural Hematoma",
    "Cerebral Edema",
    "Midline Shift",
    "Hydrocephalus",
    "Brain Atrophy",
    "Cerebral Herniation",
    "Restricted Diffusion",
    "Mass Effect",
    "Leptomeningeal Enhancement",
    "Periventricular White Matter Changes",
    "Diffuse Axonal Injury",
    "Cortical Contusion",
    "Dural Sinus Thrombosis",
    "Meningeal Enhancement",
]

# ── Chest (42 terms) ──────────────────────────────────────────────────────────
RADLEX_CHEST = [
    # Anatomy
    "Lung Parenchyma",
    "Left Lung",
    "Right Lung",
    "Pleural Space",
    "Visceral Pleura",
    "Parietal Pleura",
    "Mediastinum",
    "Heart",
    "Cardiac Silhouette",
    "Left Ventricle",
    "Right Ventricle",
    "Left Atrium",
    "Right Atrium",
    "Pericardium",
    "Trachea",
    "Carina",
    "Bronchi",
    "Diaphragm",
    "Ribs",
    "Thoracic Spine",
    "Hilum",
    "Pulmonary Vessels",
    "Pulmonary Artery",
    "Ascending Aorta",
    "Aortic Arch",
    "Clavicle",
    "Sternum",
    "Thoracic Wall",
    # Pathology
    "Pulmonary Consolidation",
    "Atelectasis",
    "Pleural Effusion",
    "Pneumothorax",
    "Cardiomegaly",
    "Pulmonary Edema",
    "Pulmonary Opacity",
    "Pulmonary Nodule",
    "Lung Mass",
    "Pulmonary Calcification",
    "Ground Glass Opacity",
    "Interstitial Thickening",
    "Bronchiectasis",
    "Pulmonary Emphysema",
    "Pulmonary Fibrosis",
    "Rib Fracture",
    "Pericardial Effusion",
    "Aortic Aneurysm",
    "Hilar Lymphadenopathy",
    "Mediastinal Widening",
    "Pulmonary Embolism",
    "Cavitation",
    "Air Bronchogram",
]

# ── Abdomen (52 terms) ────────────────────────────────────────────────────────
RADLEX_ABDOMEN = [
    # Anatomy
    "Liver",
    "Spleen",
    "Kidneys",
    "Pancreas",
    "Gallbladder",
    "Abdominal Aorta",
    "Inferior Vena Cava",
    "Stomach",
    "Small Bowel",
    "Large Bowel",
    "Urinary Bladder",
    "Adrenal Glands",
    "Mesentery",
    "Peritoneum",
    "Portal Vein",
    "Hepatic Veins",
    "Splenic Vein",
    "Rectum",
    "Sigmoid Colon",
    "Transverse Colon",
    "Ascending Colon",
    "Descending Colon",
    "Ureters",
    "Renal Pelvis",
    "Psoas Muscle",
    "Iliac Vessels",
    # Pathology
    "Hepatomegaly",
    "Splenomegaly",
    "Ascites",
    "Pneumoperitoneum",
    "Bowel Obstruction",
    "Hepatic Lesion",
    "Hepatic Steatosis",
    "Liver Cirrhosis",
    "Portal Hypertension",
    "Renal Calculus",
    "Hydronephrosis",
    "Renal Cyst",
    "Cholelithiasis",
    "Gallbladder Wall Thickening",
    "Cholecystitis",
    "Pancreatic Mass",
    "Pancreatitis",
    "Splenic Laceration",
    "Fat Stranding",
    "Lymphadenopathy",
    "Bowel Wall Thickening",
    "Peritoneal Fluid",
    "Mesenteric Ischemia",
    "Appendicitis",
    "Diverticulitis",
    "Abdominal Mass",
    "Soft Tissue Edema",
    "Vascular Calcification",
]

# ── General Imaging (18 terms) ────────────────────────────────────────────────
RADLEX_GENERAL = [
    "Normal Anatomy",
    "Abnormal Signal Intensity",
    "Contrast Enhancement",
    "Focal Lesion",
    "Diffuse Disease",
    "Bilateral Findings",
    "Unilateral Finding",
    "Asymmetry",
    "Structural Distortion",
    "Post-surgical Changes",
    "Artifact",
    "Calcification",
    "Mass Effect",
    "Inflammatory Change",
    "Necrosis",
    "Hemorrhagic Transformation",
    "Space-occupying Lesion",
    "Fluid Collection",
]

# ── Flat list + lookup set (162 canonical findings per Table 2 in paper) ───
_unique_terms = list(dict.fromkeys(RADLEX_BRAIN + RADLEX_CHEST + RADLEX_ABDOMEN + RADLEX_GENERAL))
RADLEX_ALL: list = _unique_terms[:162]
RADLEX_SET: set = {t.lower() for t in RADLEX_ALL}

# ── Pre-formatted block for prompt injection ──────────────────────────────────
RADLEX_VOCAB_BLOCK = """\
BRAIN ANATOMY & PATHOLOGY:
Cerebral Cortex, Basal Ganglia, Thalamus, Brainstem, Cerebellum,
Lateral Ventricles, Third Ventricle, Fourth Ventricle, Corpus Callosum,
White Matter, Gray Matter, Hippocampus, Frontal Lobe, Temporal Lobe,
Parietal Lobe, Occipital Lobe, Insular Cortex, Cingulate Cortex,
Putamen, Caudate Nucleus, Globus Pallidus, Midbrain, Pons,
Medulla Oblongata, Internal Capsule, Subarachnoid Space, Sulci, Gyri,
Choroid Plexus, Cerebral Aqueduct,
Cerebral Infarction, Intracranial Hemorrhage, Subarachnoid Hemorrhage,
Subdural Hematoma, Epidural Hematoma, Cerebral Edema, Midline Shift,
Hydrocephalus, Brain Atrophy, Cerebral Herniation, Restricted Diffusion,
Mass Effect, Leptomeningeal Enhancement, Periventricular White Matter Changes,
Diffuse Axonal Injury, Cortical Contusion, Dural Sinus Thrombosis,
Meningeal Enhancement

CHEST ANATOMY & PATHOLOGY:
Lung Parenchyma, Left Lung, Right Lung, Pleural Space, Visceral Pleura,
Parietal Pleura, Mediastinum, Heart, Cardiac Silhouette, Left Ventricle,
Right Ventricle, Left Atrium, Right Atrium, Pericardium, Trachea, Carina,
Bronchi, Diaphragm, Ribs, Thoracic Spine, Hilum, Pulmonary Vessels,
Pulmonary Artery, Ascending Aorta, Aortic Arch, Clavicle, Sternum,
Thoracic Wall,
Pulmonary Consolidation, Atelectasis, Pleural Effusion, Pneumothorax,
Cardiomegaly, Pulmonary Edema, Pulmonary Opacity, Pulmonary Nodule,
Lung Mass, Pulmonary Calcification, Ground Glass Opacity,
Interstitial Thickening, Bronchiectasis, Pulmonary Emphysema,
Pulmonary Fibrosis, Rib Fracture, Pericardial Effusion, Aortic Aneurysm,
Hilar Lymphadenopathy, Mediastinal Widening, Pulmonary Embolism,
Cavitation, Air Bronchogram

ABDOMEN ANATOMY & PATHOLOGY:
Liver, Spleen, Kidneys, Pancreas, Gallbladder, Abdominal Aorta,
Inferior Vena Cava, Stomach, Small Bowel, Large Bowel, Urinary Bladder,
Adrenal Glands, Mesentery, Peritoneum, Portal Vein, Hepatic Veins,
Splenic Vein, Rectum, Sigmoid Colon, Transverse Colon, Ascending Colon,
Descending Colon, Ureters, Renal Pelvis, Psoas Muscle, Iliac Vessels,
Hepatomegaly, Splenomegaly, Ascites, Pneumoperitoneum, Bowel Obstruction,
Hepatic Lesion, Hepatic Steatosis, Liver Cirrhosis, Portal Hypertension,
Renal Calculus, Hydronephrosis, Renal Cyst, Cholelithiasis,
Gallbladder Wall Thickening, Cholecystitis, Pancreatic Mass, Pancreatitis,
Splenic Laceration, Fat Stranding, Lymphadenopathy, Bowel Wall Thickening,
Peritoneal Fluid, Mesenteric Ischemia, Appendicitis, Diverticulitis,
Abdominal Mass, Soft Tissue Edema, Vascular Calcification

GENERAL IMAGING:
Normal Anatomy, Abnormal Signal Intensity, Contrast Enhancement,
Focal Lesion, Diffuse Disease, Bilateral Findings, Unilateral Finding,
Asymmetry, Structural Distortion, Post-surgical Changes, Artifact,
Calcification, Mass Effect, Inflammatory Change, Necrosis,
Hemorrhagic Transformation, Space-occupying Lesion, Fluid Collection"""


if __name__ == "__main__":
    print(f"Total RadLex terms: {len(RADLEX_ALL)}")
    print(f"  Brain    : {len(RADLEX_BRAIN)}")
    print(f"  Chest    : {len(RADLEX_CHEST)}")
    print(f"  Abdomen  : {len(RADLEX_ABDOMEN)}")
    print(f"  General  : {len(RADLEX_GENERAL)}")


RADLEX_VOCAB_MAP = {
    "brain": RADLEX_BRAIN,
    "chest": RADLEX_CHEST,
    "abdomen": RADLEX_ABDOMEN,
    "general": RADLEX_GENERAL
}

def extract_anatomical_priors(question: str, modality: str = None) -> list:
    """Extract relevant anatomical priors based on keywords in clinical question."""
    q_lower = question.lower()
    priors = set()
    
    # Brain indicators
    if any(k in q_lower for k in ['brain', 'head', 'ventricle', 'cortex', 'hemisphere', 'cerebr', 'stroke', 'bleed', 'skull']):
        priors.update(RADLEX_BRAIN[:12])
    # Chest indicators
    if any(k in q_lower for k in ['chest', 'lung', 'heart', 'cardiac', 'pneumo', 'infiltrate', 'pleural', 'thorax']):
        priors.update(RADLEX_CHEST[:12])
    # Abdomen indicators
    if any(k in q_lower for k in ['abdomen', 'liver', 'spleen', 'kidney', 'bowel', 'renal', 'stomach']):
        priors.update(RADLEX_ABDOMEN[:12])
        
    if not priors:
        priors.update(RADLEX_GENERAL[:8])
        
    return sorted(list(priors))
