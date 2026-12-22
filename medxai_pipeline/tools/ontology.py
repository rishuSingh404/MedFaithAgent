"""
MedXAI Ontology Lookup Tool

Medical ontology integration for SNOMED CT, UMLS, and LOINC.
Provides concept validation and standardization.
"""

import logging
import json
import re
from typing import Dict, Optional, List
from pathlib import Path

import requests

import sys
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from config import (
    UMLS_API_KEY,
    UMLS_API_URL,
    CACHE_DIR,
    ONTOLOGY_CACHE_TTL,
    SKIP_ONTOLOGY_VALIDATION,
    ONTOLOGY_RELAXED,
)
from schemas import OntologyLookupResponse
from utils.tracing import trace_call
from utils.cache import cached_call

logger = logging.getLogger(__name__)


# Common medical concept mappings (fallback when API unavailable)
COMMON_CONCEPTS = {
    # Chest X-ray findings
    "pleural effusion": {"ontology_id": "SNOMED:60046008", "preferred_term": "Pleural effusion"},
    "pneumothorax": {"ontology_id": "SNOMED:36118008", "preferred_term": "Pneumothorax"},
    "cardiomegaly": {"ontology_id": "SNOMED:8186001", "preferred_term": "Cardiomegaly"},
    "pulmonary edema": {"ontology_id": "SNOMED:19242006", "preferred_term": "Pulmonary edema"},
    "consolidation": {"ontology_id": "SNOMED:95436001", "preferred_term": "Lung consolidation"},
    "atelectasis": {"ontology_id": "SNOMED:46621007", "preferred_term": "Atelectasis"},
    "pneumonia": {"ontology_id": "SNOMED:233604007", "preferred_term": "Pneumonia"},
    "nodule": {"ontology_id": "SNOMED:27925004", "preferred_term": "Nodule"},
    "mass": {"ontology_id": "SNOMED:4147007", "preferred_term": "Mass"},
    "fracture": {"ontology_id": "SNOMED:125605004", "preferred_term": "Fracture"},
    "infiltrate": {"ontology_id": "SNOMED:233746002", "preferred_term": "Pulmonary infiltrate"},
    "opacity": {"ontology_id": "SNOMED:282290005", "preferred_term": "Opacity"},
    "calcification": {"ontology_id": "SNOMED:6727006", "preferred_term": "Calcification"},
    
    # Anatomical structures
    "lung": {"ontology_id": "SNOMED:39607008", "preferred_term": "Lung structure"},
    "lung parenchyma": {"ontology_id": "SNOMED:39607008", "preferred_term": "Lung parenchyma"},
    "right lung": {"ontology_id": "SNOMED:3341006", "preferred_term": "Right lung structure"},
    "left lung": {"ontology_id": "SNOMED:44029006", "preferred_term": "Left lung structure"},
    "heart": {"ontology_id": "SNOMED:80891009", "preferred_term": "Heart structure"},
    "mediastinum": {"ontology_id": "SNOMED:72410000", "preferred_term": "Mediastinum"},
    "diaphragm": {"ontology_id": "SNOMED:5798000", "preferred_term": "Diaphragm structure"},
    "alveoli": {"ontology_id": "SNOMED:39607008", "preferred_term": "Pulmonary alveoli"},
    "bronchioles": {"ontology_id": "SNOMED:39607008", "preferred_term": "Bronchioles"},
    "interstitium": {"ontology_id": "SNOMED:39607008", "preferred_term": "Pulmonary interstitium"},
    "pulmonary vessels": {"ontology_id": "SNOMED:39607008", "preferred_term": "Pulmonary vessels"},
    "hilar lymph nodes": {"ontology_id": "SNOMED:91691001", "preferred_term": "Hilar lymph nodes"},
    "situs inversus": {"ontology_id": "SNOMED:253220008", "preferred_term": "Situs inversus"},
    "pleura": {"ontology_id": "SNOMED:39607008", "preferred_term": "Pleura"},
    "rib": {"ontology_id": "SNOMED:113197003", "preferred_term": "Rib structure"},
    "spine": {"ontology_id": "SNOMED:421060004", "preferred_term": "Vertebral column"},
    "trachea": {"ontology_id": "SNOMED:44567001", "preferred_term": "Trachea structure"},
    "aorta": {"ontology_id": "SNOMED:15825003", "preferred_term": "Aorta"},
    "aortic root": {"ontology_id": "SNOMED:181220002", "preferred_term": "Aortic root"},
    "aortic arch": {"ontology_id": "SNOMED:181220002", "preferred_term": "Aortic arch"},
    "ascending aorta": {"ontology_id": "SNOMED:181220002", "preferred_term": "Ascending aorta"},
    "descending aorta": {"ontology_id": "SNOMED:181220002", "preferred_term": "Descending aorta"},
    "aortic aneurysm": {"ontology_id": "SNOMED:72341001", "preferred_term": "Aortic aneurysm"},
    "aortic dilation": {"ontology_id": "SNOMED:442021009", "preferred_term": "Aortic dilation"},
    "hilum": {"ontology_id": "SNOMED:91691001", "preferred_term": "Pulmonary hilum"},
    "costophrenic angle": {"ontology_id": "SNOMED:67104008", "preferred_term": "Costophrenic angle"},
    "pericardium": {"ontology_id": "SNOMED:181220002", "preferred_term": "Pericardium"},
    "pericardial space": {"ontology_id": "SNOMED:181220002", "preferred_term": "Pericardial space"},
    "pulmonary vasculature": {"ontology_id": "SNOMED:39607008", "preferred_term": "Pulmonary vasculature"},
    "pulmonary artery": {"ontology_id": "SNOMED:181220002", "preferred_term": "Pulmonary artery"},
    
    # Brain/head
    "brain": {"ontology_id": "SNOMED:12738006", "preferred_term": "Brain structure"},
    "ventricle": {"ontology_id": "SNOMED:35764002", "preferred_term": "Cerebral ventricle"},
    "skull": {"ontology_id": "SNOMED:89546000", "preferred_term": "Skull structure"},
    "pineal": {"ontology_id": "SNOMED:45793000", "preferred_term": "Pineal body"},
    
    # Abdomen
    "liver": {"ontology_id": "SNOMED:10200004", "preferred_term": "Liver structure"},
    "kidney": {"ontology_id": "SNOMED:64033007", "preferred_term": "Kidney structure"},
    "spleen": {"ontology_id": "SNOMED:78961009", "preferred_term": "Spleen structure"},
    "pancreas": {"ontology_id": "SNOMED:15776009", "preferred_term": "Pancreas structure"},
    "gallbladder": {"ontology_id": "SNOMED:28231008", "preferred_term": "Gallbladder structure"},
    
    # Imaging terms
    "normal": {"ontology_id": "SNOMED:17621005", "preferred_term": "Normal"},
    "abnormal": {"ontology_id": "SNOMED:263654008", "preferred_term": "Abnormal"},
    "enlargement": {"ontology_id": "SNOMED:442021009", "preferred_term": "Enlargement"},
    "thickening": {"ontology_id": "SNOMED:63820009", "preferred_term": "Thickening"},
}


# Concept relationships for deterministic repair policy
# Maps ontology IDs to related concepts (sibling/parent/child)
CONCEPT_RELATIONSHIPS = {
    # Aortic findings and structures
    "SNOMED:72341001": {  # Aortic aneurysm
        "siblings": ["SNOMED:442021009"],  # Aortic dilation
        "parent": "SNOMED:15825003",       # Aorta
        "children": []
    },
    "SNOMED:442021009": {  # Aortic dilation
        "siblings": ["SNOMED:72341001"],  # Aortic aneurysm
        "parent": "SNOMED:15825003",       # Aorta
        "children": []
    },
    "SNOMED:15825003": {  # Aorta
        "siblings": [],
        "parent": None,
        "children": ["SNOMED:181220002", "SNOMED:72341001", "SNOMED:442021009"]  # Root, arch, aneurysm, dilation
    },
    "SNOMED:181220002": {  # Aortic root/arch (shared ID in lookup)
        "siblings": [],
        "parent": "SNOMED:15825003",  # Aorta
        "children": []
    },
    
    # Lung findings
    "SNOMED:60046008": {  # Pleural effusion
        "siblings": ["SNOMED:36118008", "SNOMED:233604007"],  # Pneumothorax, Pneumonia
        "parent": "SNOMED:39607008",  # Lung
        "children": []
    },
    "SNOMED:36118008": {  # Pneumothorax
        "siblings": ["SNOMED:60046008", "SNOMED:233604007"],  # Pleural effusion, Pneumonia
        "parent": "SNOMED:39607008",  # Lung
        "children": []
    },
    "SNOMED:233604007": {  # Pneumonia
        "siblings": ["SNOMED:60046008", "SNOMED:95436001"],  # Pleural effusion, Consolidation
        "parent": "SNOMED:39607008",  # Lung
        "children": []
    },
    "SNOMED:95436001": {  # Lung consolidation
        "siblings": ["SNOMED:233604007", "SNOMED:46621007"],  # Pneumonia, Atelectasis
        "parent": "SNOMED:39607008",  # Lung
        "children": []
    },
    "SNOMED:46621007": {  # Atelectasis
        "siblings": ["SNOMED:95436001", "SNOMED:19242006"],  # Consolidation, Pulmonary edema
        "parent": "SNOMED:39607008",  # Lung
        "children": []
    },
    "SNOMED:19242006": {  # Pulmonary edema
        "siblings": ["SNOMED:46621007", "SNOMED:233746002"],  # Atelectasis, Infiltrate
        "parent": "SNOMED:39607008",  # Lung
        "children": []
    },
    
    # Mass/nodule findings
    "SNOMED:4147007": {  # Mass
        "siblings": ["SNOMED:27925004"],  # Nodule
        "parent": None,
        "children": []
    },
    "SNOMED:27925004": {  # Nodule
        "siblings": ["SNOMED:4147007"],  # Mass
        "parent": None,
        "children": []
    },
    
    # Cardiac findings
    "SNOMED:8186001": {  # Cardiomegaly
        "siblings": ["SNOMED:442021009"],  # Enlargement
        "parent": "SNOMED:80891009",  # Heart
        "children": []
    },
    "SNOMED:80891009": {  # Heart
        "siblings": [],
        "parent": None,
        "children": ["SNOMED:8186001", "SNOMED:181220002"]  # Cardiomegaly, Pericardium
    },
    
    # Anatomical structures
    "SNOMED:39607008": {  # Lung
        "siblings": ["SNOMED:80891009"],  # Heart
        "parent": None,
        "children": ["SNOMED:3341006", "SNOMED:44029006", "SNOMED:60046008", "SNOMED:36118008"]
    },
    "SNOMED:3341006": {  # Right lung
        "siblings": ["SNOMED:44029006"],  # Left lung
        "parent": "SNOMED:39607008",  # Lung
        "children": []
    },
    "SNOMED:44029006": {  # Left lung
        "siblings": ["SNOMED:3341006"],  # Right lung
        "parent": "SNOMED:39607008",  # Lung
        "children": []
    },
}


class OntologyLookup:
    """
    Medical ontology lookup service.
    
    Provides standardized terminology validation and mapping
    for SNOMED CT, UMLS, and LOINC.
    """
    
    def __init__(
        self,
        umls_api_key: Optional[str] = None,
        use_cache: bool = True
    ):
        """
        Initialize ontology lookup.
        
        Args:
            umls_api_key: UMLS API key for online lookups
            use_cache: Whether to use local cache
        """
        self.api_key = umls_api_key or UMLS_API_KEY
        self.use_cache = use_cache
        self._cache: Dict[str, OntologyLookupResponse] = {}
        
        # Load local cache if exists
        self.cache_file = CACHE_DIR / "ontology_cache.json"
        if self.use_cache and self.cache_file.exists():
            try:
                with open(self.cache_file) as f:
                    self._cache = json.load(f)
                logger.info(f"Loaded {len(self._cache)} cached ontology entries")
            except Exception as e:
                logger.warning(f"Failed to load ontology cache: {e}")
    
    def _save_cache(self):
        """Save cache to disk."""
        if not self.use_cache:
            return
        try:
            with open(self.cache_file, "w") as f:
                json.dump(self._cache, f)
        except Exception as e:
            logger.warning(f"Failed to save ontology cache: {e}")
    
    def _normalize_text(self, text: str) -> str:
        """Normalize concept text for matching."""
        # Lowercase
        text = text.lower().strip()
        # Remove common modifiers
        text = re.sub(r"\b(the|a|an|of|in|on|at)\b", "", text)
        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text
    
    def _lookup_local(self, text: str) -> Optional[Dict]:
        """
        Look up concept in local mapping.
        
        Args:
            text: Concept text
            
        Returns:
            Mapping dict or None
        """
        normalized = self._normalize_text(text)
        
        # Exact match
        if normalized in COMMON_CONCEPTS:
            return COMMON_CONCEPTS[normalized]
        
        # Partial match (concept contains key term)
        for key, value in COMMON_CONCEPTS.items():
            if key in normalized or normalized in key:
                return value
        
        return None
    
    def _lookup_umls(self, text: str) -> Optional[Dict]:
        """
        Look up concept via UMLS API.
        
        Args:
            text: Concept text
            
        Returns:
            Mapping dict or None
        """
        if not self.api_key:
            return None
        
        try:
            # UMLS search endpoint
            url = f"{UMLS_API_URL}/search/current"
            params = {
                "apiKey": self.api_key,
                "string": text,
                "inputType": "atom",
                "searchType": "words",
                "returnIdType": "concept",
                "pageSize": 5
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            results = data.get("result", {}).get("results", [])
            if not results:
                return None
            
            # Get first result
            result = results[0]
            cui = result.get("ui", "")
            name = result.get("name", text)
            
            return {
                "ontology_id": f"UMLS:{cui}",
                "preferred_term": name,
                "source": "UMLS"
            }
            
        except Exception as e:
            logger.warning(f"UMLS API lookup failed: {e}")
            return None
    
    def lookup(self, text: str) -> OntologyLookupResponse:
        """
        Look up a clinical concept in medical ontologies.
        
        Args:
            text: Concept text to look up
            
        Returns:
            OntologyLookupResponse with mapping or None values
        """
        normalized = self._normalize_text(text)
        
        # Check cache
        if normalized in self._cache:
            cached = self._cache[normalized]
            return OntologyLookupResponse(**cached)
        
        # Try local mapping first
        result = self._lookup_local(text)
        
        # Try UMLS API if local fails
        if result is None:
            result = self._lookup_umls(text)
        
        if result is None:
            # Use INFO level instead of WARNING since we have relaxed mapping
            logger.debug(f"No ontology mapping found for: {text} (will use relaxed mapping)")
            return OntologyLookupResponse(
                ontology_id=None,
                preferred_term=None,
                source=None
            )
        
        # Add source if not present
        if "source" not in result:
            if result["ontology_id"].startswith("SNOMED"):
                result["source"] = "SNOMED"
            elif result["ontology_id"].startswith("UMLS"):
                result["source"] = "UMLS"
            elif result["ontology_id"].startswith("LOINC"):
                result["source"] = "LOINC"
            else:
                result["source"] = "UNKNOWN"
        
        # Cache result
        self._cache[normalized] = result
        self._save_cache()
        
        logger.info(f"Ontology lookup: '{text}' -> {result['ontology_id']}")
        
        return OntologyLookupResponse(**result)
    
    def validate_concepts(self, concepts: List[str], relaxed: bool = True, skip_validation: bool = False) -> List[Dict]:
        """
        Validate and map multiple concepts.
        
        Args:
            concepts: List of concept strings
            relaxed: If True, allow concepts without perfect mapping (use concept name as fallback)
            skip_validation: If True, skip ontology lookup entirely and accept all concepts
            
        Returns:
            List of valid concepts with ontology IDs
        """
        valid = []
        for concept in concepts:
            # Skip validation mode: accept everything
            if skip_validation:
                # Use simple hash-based ID
                concept_id = f"CONCEPT:{abs(hash(concept.lower())) % 1000000:06d}"
                valid.append({
                    "concept": concept,
                    "ontology_id": concept_id,
                    "preferred_term": concept
                })
                continue
            
            result = self.lookup(concept)
            
            if result.ontology_id:
                # Perfect match
                valid.append({
                    "concept": concept,
                    "ontology_id": result.ontology_id,
                    "preferred_term": result.preferred_term or concept
                })
            elif relaxed:
                # Relaxed mode: use concept name as fallback ontology ID
                # Extract key term from concept for better matching
                key_term = concept.split()[0] if concept.split() else concept
                fallback_id = f"SNOMED:UNMAPPED_{key_term.upper()}"
                valid.append({
                    "concept": concept,
                    "ontology_id": fallback_id,
                    "preferred_term": concept
                })
                # Use debug level to reduce noise (relaxed mapping is expected)
                logger.debug(f"Using relaxed mapping for '{concept}' -> {fallback_id}")
        return valid
    
    def get_related_concepts(self, ontology_id: str, blacklist: set = None) -> List[Dict]:
        """
        Get related concepts (sibling/parent/child) for a given ontology ID.
        Used for deterministic repair policy in Actor-Critic loop.
        
        Args:
            ontology_id: SNOMED/UMLS ontology ID
            blacklist: Set of ontology IDs to exclude from results
            
        Returns:
            List of related concepts with 'concept', 'ontology_id', 'relation' keys
        """
        if blacklist is None:
            blacklist = set()
        
        related = []
        
        # Check static relationship table
        if ontology_id in CONCEPT_RELATIONSHIPS:
            rels = CONCEPT_RELATIONSHIPS[ontology_id]
            
            # Add siblings
            for sib_id in rels.get("siblings", []):
                if sib_id not in blacklist:
                    # Find concept name from COMMON_CONCEPTS
                    concept_name = self._find_concept_name(sib_id)
                    if concept_name:
                        related.append({
                            "concept": concept_name,
                            "ontology_id": sib_id,
                            "relation": "sibling"
                        })
            
            # Add parent if it exists
            parent_id = rels.get("parent")
            if parent_id and parent_id not in blacklist:
                concept_name = self._find_concept_name(parent_id)
                if concept_name:
                    related.append({
                        "concept": concept_name,
                        "ontology_id": parent_id,
                        "relation": "parent"
                    })
            
            # Add children
            for child_id in rels.get("children", []):
                if child_id not in blacklist:
                    concept_name = self._find_concept_name(child_id)
                    if concept_name:
                        related.append({
                            "concept": concept_name,
                            "ontology_id": child_id,
                            "relation": "child"
                        })
        
        if related:
            logger.info(f"Found {len(related)} related concepts for {ontology_id}")
        else:
            logger.info(f"No related concepts found for {ontology_id}")
        
        return related
    
    def _find_concept_name(self, ontology_id: str) -> Optional[str]:
        """
        Find concept name from ontology ID by searching COMMON_CONCEPTS.
        
        Args:
            ontology_id: SNOMED/UMLS ontology ID
            
        Returns:
            Concept name or None if not found
        """
        for concept_name, info in COMMON_CONCEPTS.items():
            if info["ontology_id"] == ontology_id:
                return info["preferred_term"]
        return None


# Global lookup instance
_lookup: Optional[OntologyLookup] = None


def get_lookup() -> OntologyLookup:
    """Get or create global ontology lookup instance."""
    global _lookup
    if _lookup is None:
        _lookup = OntologyLookup()
    return _lookup


@trace_call("ontology_lookup")
@cached_call("ontology_lookup")
def ontology_lookup(text: str) -> Dict:
    """
    Look up a clinical concept in medical ontologies.
    
    Args:
        text: Concept text to look up
        
    Returns:
        Dict with "ontology_id" and "preferred_term" (None if not found)
    """
    lookup = get_lookup()
    result = lookup.lookup(text)
    return {
        "ontology_id": result.ontology_id,
        "preferred_term": result.preferred_term
    }


def validate_and_map_concepts(concepts: List[str], relaxed: bool = None, skip_validation: bool = None) -> List[Dict]:
    """
    Validate multiple concepts and return only those with valid mappings.
    
    Args:
        concepts: List of concept strings
        relaxed: If True, allow concepts without perfect mapping (use concept name as fallback)
                 If None, uses ONTOLOGY_RELAXED from config
        skip_validation: If True, skip ontology lookup entirely and accept ALL concepts
                         If None, uses SKIP_ONTOLOGY_VALIDATION from config
        
    Returns:
        List of valid concepts with ontology info
    """
    lookup = get_lookup()
    # Use config defaults if not specified
    if relaxed is None:
        relaxed = ONTOLOGY_RELAXED
    if skip_validation is None:
        skip_validation = SKIP_ONTOLOGY_VALIDATION
    return lookup.validate_concepts(concepts, relaxed=relaxed, skip_validation=skip_validation)


def get_ontology_siblings(ontology_id: str, blacklist: set = None) -> List[str]:
    """
    Get sibling concept names for a given ontology ID.
    Used for deterministic REPLACE action in Actor-Critic loop.
    
    Args:
        ontology_id: SNOMED/UMLS ontology ID
        blacklist: Set of ontology IDs or concept names to exclude
        
    Returns:
        List of sibling concept names (strings)
    """
    if blacklist is None:
        blacklist = set()
    
    lookup = get_lookup()
    related = lookup.get_related_concepts(ontology_id, blacklist)
    
    # Extract just the sibling names, prioritize siblings over parent/children
    siblings = [r["concept"] for r in related if r["relation"] == "sibling"]
    
    # If no siblings, try parent
    if not siblings:
        parents = [r["concept"] for r in related if r["relation"] == "parent"]
        siblings.extend(parents)
    
    # If still nothing, try children  
    if not siblings:
        children = [r["concept"] for r in related if r["relation"] == "child"]
        siblings.extend(children)
    
    return siblings
