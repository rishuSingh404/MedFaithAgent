"""
MedXAI Anatomical Priors

Provides domain-specific anatomical concepts based on question keywords
to improve concept generation quality and grounding success rate.
"""

import re
import logging
from typing import List, Set

logger = logging.getLogger(__name__)


# Anatomical knowledge base: keyword → related structures
ANATOMY_MAP = {
    # Cardiovascular
    "aorta": ["Aorta", "Aortic Root", "Aortic Arch", "Ascending Aorta", "Descending Aorta", "Heart", "Mediastinum"],
    "aortic": ["Aorta", "Aortic Root", "Aortic Arch", "Heart", "Mediastinum"],
    "heart": ["Heart", "Cardiac Silhouette", "Left Ventricle", "Right Ventricle", "Atria", "Pericardium", "Mediastinum"],
    "cardiac": ["Heart", "Cardiac Silhouette", "Pericardium", "Mediastinum"],
    "pericardial": ["Pericardium", "Heart", "Pericardial Space"],
    "pericardium": ["Pericardium", "Heart", "Pericardial Space"],
    
    # Pulmonary
    "lung": ["Lung", "Right Lung", "Left Lung", "Lung Parenchyma", "Pleura", "Pulmonary Vessels"],
    "pulmonary": ["Lung", "Pulmonary Vessels", "Pulmonary Artery", "Hilum"],
    "pleura": ["Pleura", "Pleural Space", "Lung"],
    "pleural": ["Pleura", "Pleural Space", "Lung"],
    "pneumonia": ["Lung", "Lung Parenchyma", "Consolidation"],
    "pneumothorax": ["Pleura", "Pleural Space", "Lung"],
    "effusion": ["Pleura", "Pleural Space", "Lung"],
    
    # Mediastinal
    "mediastinum": ["Mediastinum", "Heart", "Aorta", "Trachea", "Esophagus"],
    "mediastinal": ["Mediastinum", "Lymph Nodes", "Thymus"],
    "hilar": ["Hilum", "Hilar Lymph Nodes", "Pulmonary Vessels", "Bronchi"],
    "hilum": ["Hilum", "Hilar Lymph Nodes", "Pulmonary Vessels", "Bronchi"],
    
    # Airways
    "trachea": ["Trachea", "Bronchi", "Carina", "Mediastinum"],
    "bronchi": ["Bronchi", "Trachea", "Hilum"],
    "airway": ["Trachea", "Bronchi", "Lung"],
    
    # Digestive
    "liver": ["Liver", "Right Upper Quadrant", "Hepatic Vessels"],
    "hepatic": ["Liver", "Hepatic Vessels", "Portal Vein"],
    "spleen": ["Spleen", "Left Upper Quadrant"],
    "splenic": ["Spleen", "Splenic Vessels"],
    "stomach": ["Stomach", "Gastric Fundus"],
    "bowel": ["Bowel", "Small Bowel", "Large Bowel", "Colon"],
    "intestine": ["Bowel", "Small Bowel", "Large Bowel"],
    
    # Skeletal
    "rib": ["Ribs", "Thoracic Cage", "Clavicle"],
    "spine": ["Spine", "Vertebrae", "Thoracic Spine"],
    "clavicle": ["Clavicle", "Shoulder"],
    "scapula": ["Scapula", "Shoulder"],
    "bone": ["Bone", "Skeletal Structures"],
    "fracture": ["Bone", "Ribs", "Clavicle"],
    
    # Pathologies
    "mass": ["Mass", "Lesion", "Nodule"],
    "nodule": ["Nodule", "Lung", "Lesion"],
    "lesion": ["Lesion", "Mass"],
    "opacity": ["Opacity", "Lung", "Consolidation"],
    "infiltrate": ["Infiltrate", "Lung", "Consolidation"],
    "consolidation": ["Consolidation", "Lung", "Pneumonia"],
    "edema": ["Edema", "Lung", "Pulmonary Edema"],
    "cardiomegaly": ["Heart", "Cardiac Silhouette"],
    "enlarged": ["Enlarged Structure"],
    
    # General anatomical terms
    "diaphragm": ["Diaphragm", "Lung Bases"],
    "costophrenic": ["Costophrenic Angle", "Diaphragm", "Pleura"],
    "apex": ["Lung Apex", "Lung"],
    "base": ["Lung Bases", "Diaphragm"],
}


# Common medical question patterns
PATHOLOGY_KEYWORDS = {
    "aneurysm", "dilation", "enlarged", "abnormal", "mass", "nodule", 
    "opacity", "infiltrate", "effusion", "pneumothorax", "fracture",
    "pneumonia", "edema", "cardiomegaly", "lymphadenopathy"
}


def extract_keywords(question: str) -> Set[str]:
    """
    Extract anatomical keywords from question.
    
    Args:
        question: Natural language question
        
    Returns:
        Set of extracted keywords
    """
    # Convert to lowercase and remove punctuation
    question_clean = re.sub(r'[^\w\s]', ' ', question.lower())
    
    # Extract individual words
    words = set(question_clean.split())
    
    # Find multi-word matches (e.g., "aortic aneurysm")
    keywords = set()
    for key in ANATOMY_MAP.keys():
        if key in question_clean:
            keywords.add(key)
    
    # Also check individual words
    keywords.update(words & ANATOMY_MAP.keys())
    
    return keywords


def get_anatomy_priors(question: str, max_concepts: int = 5) -> List[str]:
    """
    Get anatomical priors based on question keywords.
    
    Args:
        question: Natural language question
        max_concepts: Maximum number of concepts to return
        
    Returns:
        List of relevant anatomical concepts
    """
    keywords = extract_keywords(question)
    
    if not keywords:
        logger.debug(f"No anatomical keywords found in question: {question}")
        return []
    
    # Collect concepts from all matched keywords
    concepts = []
    seen = set()
    
    for keyword in keywords:
        if keyword in ANATOMY_MAP:
            for concept in ANATOMY_MAP[keyword]:
                if concept not in seen:
                    concepts.append(concept)
                    seen.add(concept)
    
    # Limit to max_concepts
    result = concepts[:max_concepts]
    
    logger.info(f"Extracted priors from '{question}': {result}")
    
    return result


def get_anatomy_priors_formatted(question: str, max_concepts: int = 5) -> str:
    """
    Get anatomical priors as a formatted string for prompt injection.
    
    Args:
        question: Natural language question
        max_concepts: Maximum number of concepts to return
        
    Returns:
        Comma-separated string of concepts
    """
    priors = get_anatomy_priors(question, max_concepts)
    if not priors:
        return ""
    return ", ".join(priors)
