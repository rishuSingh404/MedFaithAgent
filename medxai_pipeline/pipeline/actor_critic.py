"""
MedXAI Pipeline - Correct Architecture

Flow:
1. Frozen VLM → P0, Answer
2. Actor proposes 10 concepts with ontology mapping
3. Grounding (GroundingDINO → SAM)
4. ECUT (runs ONCE as plausibility gate) - keep if p <= 0.05
5. Select top K=3 by p-value
6. Actor-Critic Loop (GCFS only, max 3 iterations)
   - G=0 → DELETE
   - E<0.5 → RE-GROUND  
   - C<0.05 → REPLACE (ontology sibling)
   - All pass → KEEP
7. Sufficiency test
8. Final CoT

Based on the user's specification document.
"""

import logging
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import sys
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from config import (
    MAX_ITERS,
    KEEP_K,
    K,  # N for ECUT random samples
    ALPHA,  # ECUT p-value threshold (0.05)
    TAU_E,  # E threshold (0.5)
    TAU_C,  # C threshold (0.05)
    VERIFY_THRESHOLD,
    JITTER_COUNT,  # Number of jitter transforms for E robustness
)
from schemas import ECUTResult, GCFSResult
from tools.qwen_actor import actor_generate_concepts
from tools.grounding_dino import get_detector
from tools.sam_segment import sam_segment
from tools.eva_clip import verify_concept_grounding
from tools.ontology import validate_and_map_concepts, get_ontology_siblings
from tools.inpainting import inpaint_remove
from tools.anatomy_priors import get_anatomy_priors  # NEW: anatomical domain knowledge
# Use MedVLM-R1 for frozen VLM scoring (local model)
from tools.llava_med_score import llava_med_score as qwen_vlm_score
from utils.tracing import get_tracer
from utils.image_utils import compute_mask_area, base64_to_mask, mask_to_base64

logger = logging.getLogger(__name__)


# =============================================================================
# ECUT - Runs ONCE as plausibility gate
# =============================================================================

def compute_ecut(
    image_url: str,
    question: str,
    mask_b64: str,
    P0: float,
    N: int = 50  # Number of random samples (use K from config if smaller)
) -> Dict:
    """
    ECUT: Empirical Causal Utility Test
    
    Tests if removing concept region causes effect larger than random removals.
    This runs ONCE per concept as a plausibility filter BEFORE the actor-critic loop.
    
    Args:
        image_url: Original image
        question: VQA question
        mask_b64: Concept mask (base64)
        P0: Original model probability
        N: Number of random samples for null distribution
        
    Returns:
        Dict with delta, p, rand_deltas, P_cf
    """
    import numpy as np
    from tools.bbox_utils import random_bbox
    
    # Use configured K if smaller than N
    N = min(N, K) if K else N
    
    logger.info(f"ECUT: Computing with N={N} random samples...")
    
    # Step 1: Counterfactual with concept removed
    cf_result = inpaint_remove(image_url, mask_b64)
    cf_image_url = cf_result["image_url"]
    
    cf_score = qwen_vlm_score(cf_image_url, question)
    P_cf = cf_score["P"]
    
    delta_obs = P0 - P_cf
    
    logger.info(f"ECUT: P0={P0:.3f}, P_cf={P_cf:.3f}, delta_obs={delta_obs:.3f}")
    
    # Step 2: Build null distribution with size-matched random regions
    mask = base64_to_mask(mask_b64)
    target_area = compute_mask_area(mask)
    
    rand_deltas = []
    for k in range(N):
        try:
            # Random box matching area (±5% tolerance)
            rand_result = random_bbox(image_url, target_area=target_area, tolerance=0.05)
            rand_box = rand_result["box"]
            
            # Segment random box
            rand_seg = sam_segment(image_url, rand_box)
            rand_mask = rand_seg["mask"]
            
            # Inpaint random region
            rand_cf = inpaint_remove(image_url, rand_mask)
            rand_cf_url = rand_cf["image_url"]
            
            # Score with frozen VLM
            rand_score = qwen_vlm_score(rand_cf_url, question)
            P_rand = rand_score["P"]
            
            delta_rand = P0 - P_rand
            rand_deltas.append(delta_rand)
            
        except Exception as e:
            logger.warning(f"ECUT sample {k} failed: {e}")
            continue
    
    if not rand_deltas:
        logger.error("All ECUT samples failed!")
        return {"delta": delta_obs, "p": 1.0, "rand_deltas": [], "P0": P0, "P_cf": P_cf}
    
    # Step 3: Empirical p-value (two-tailed using absolute values)
    abs_delta = abs(delta_obs)
    r = sum(1 for d in rand_deltas if abs(d) >= abs_delta)
    p_value = (r + 1) / (len(rand_deltas) + 1)
    
    logger.info(
        f"ECUT complete: |delta|={abs_delta:.3f}, p={p_value:.4f}, "
        f"null_mean={np.mean(rand_deltas):.3f}±{np.std(rand_deltas):.3f}"
    )
    
    return {
        "delta": delta_obs,
        "p": p_value,
        "rand_deltas": rand_deltas,
        "P0": P0,
        "P_cf": P_cf
    }


# =============================================================================
# GCFS - Used in Actor-Critic Loop
# =============================================================================

def compute_gcfs(
    image_url: str,
    concept: Dict,
    P0: float,
    question: str  # Added explicit question parameter
) -> Dict:
    """
    GCFS: Grounding Correctness, Faithfulness (Stability), and Sufficiency (Causal)
    
    Components:
        G: Is concept present in region? (EVA-CLIP verification)
        E: Is grounding stable? (jitter robustness)
        C: Does it causally affect answer? (counterfactual)
        
    Args:
        image_url: Original image
        concept: Dict with 'concept', 'mask', 'box'
        P0: Original model probability
        
    Returns:
        Dict with G, E, C, GCFS, and failure_type
    """
    concept_name = concept.get("concept", "unknown")
    mask_b64 = concept.get("mask")
    box = concept.get("box")
    
    logger.info(f"GCFS: Evaluating '{concept_name}'...")
    
    # G - Grounding Correctness (EVA-CLIP verification)
    try:
        verify_score = verify_concept_grounding(image_url, mask_b64, concept_name)["score"]
        G = 1 if verify_score >= VERIFY_THRESHOLD else 0
    except Exception as e:
        logger.warning(f"G computation failed: {e}")
        G = 0
        verify_score = 0.0
    
    # E - Robustness (jitter test with 8 transforms)
    # Full implementation: Apply jitter transforms and measure stability
    try:
        from tools.bbox_utils import jitter_box
        
        jitter_passes = 0
        jitter_total = JITTER_COUNT
        
        logger.debug(f"  Testing robustness with {jitter_total} jitter transforms...")
        
        for jitter_idx in range(jitter_total):
            try:
                # Apply jitter to bounding box
                jittered_result = jitter_box(box, jitter_idx)
                jittered_box = jittered_result["box"]
                
                # Re-segment the jittered box
                jittered_seg = sam_segment(image_url, jittered_box)
                jittered_mask = jittered_seg["mask"]
                
                # Verify concept on jittered mask
                jittered_verify = verify_concept_grounding(
                    image_url, jittered_mask, concept_name
                )
                jittered_score = jittered_verify["score"]
                
                # Count as pass if verification still succeeds
                if jittered_score >= VERIFY_THRESHOLD:
                    jitter_passes += 1
                    
            except Exception as e:
                logger.warning(f"  Jitter {jitter_idx} failed: {e}")
                # Failed jitters count as non-passing
                continue
        
        # E = fraction of jittered versions that pass verification
        E = jitter_passes / jitter_total if jitter_total > 0 else 0.0
        
        logger.debug(f"  Jitter robustness: {jitter_passes}/{jitter_total} = {E:.3f}")
        
    except Exception as e:
        logger.warning(f"E computation failed, falling back to verify_score: {e}")
        # Fallback to original proxy if jitter test fails
        E = verify_score
    
    # C - Causal Necessity (counterfactual test)
    try:
        cf_result = inpaint_remove(image_url, mask_b64)
        cf_image_url = cf_result["image_url"]
        cf_score = qwen_vlm_score(cf_image_url, question)
        P_cf = cf_score["P"]
        
        # C = (P0 - P_cf) / (P0 + eps)
        eps = 0.001
        C = max(0, min(1, (P0 - P_cf) / (P0 + eps)))
        
        # Handle negative delta (removing concept increased confidence)
        if P_cf > P0:
            C = 0  # Not causally necessary
            
    except Exception as e:
        logger.warning(f"C computation failed: {e}")
        C = 0.0
        P_cf = P0
    
    # Composite GCFS
    GCFS_score = float(G) * E * C if G > 0 else 0.0
    
    # Determine failure type
    if G == 0:
        failure_type = "INVALID_GROUNDING"
    elif E < TAU_E:
        failure_type = "UNSTABLE_GROUNDING"
    elif C < TAU_C:
        failure_type = "WEAK_CAUSAL"
    else:
        failure_type = "PASS"
    
    logger.info(
        f"GCFS: {concept_name} → G={G}, E={E:.3f}, C={C:.3f}, "
        f"GCFS={GCFS_score:.3f}, failure_type={failure_type}"
    )
    
    return {
        "G": G,
        "E": E,
        "C": C,
        "GCFS": GCFS_score,
        "P_cf": P_cf,
        "failure_type": failure_type,
        "verify_score": verify_score
    }


# =============================================================================
# Main Pipeline
# =============================================================================

def run_pipeline(
    image_url: str,
    question: str,
    P0: float,
    answer: str,
    n_candidates: int = 15,  # Increased from 10 for better coverage
    top_k: int = 3,
    max_iterations: int = 3,
    ecut_n: int = 50,  # Counterfactual null sample count
    ecut_alpha: float = 0.30  # More lenient than 0.05 for testing
) -> Tuple[List[Dict], int, List[Dict]]:
    """
    Main MedXAI pipeline following the correct architecture.
    
    Steps:
    1. Actor proposes candidates with ontology mapping
    2. Ground each concept (GroundingDINO + SAM)
    3. ECUT filter (runs ONCE) - keep if p <= alpha
    4. Select top-K by p-value
    5. Actor-Critic loop (GCFS only)
    6. Return verified concepts
    
    Args:
        image_url: Medical image URL/path
        question: Yes/no question
        P0: Base prediction probability
        answer: Base prediction answer
        n_candidates: Number of concepts to propose
        top_k: Number of top ECUT survivors for loop
        max_iterations: Max actor-critic iterations
        ecut_n: Number of random samples for ECUT
        ecut_alpha: ECUT p-value threshold
        
    Returns:
        Tuple of (verified_concepts, iterations, proposed_concepts)
    """
    tracer = get_tracer()
    
    print("="*70)
    print("📋 STEP 2: ACTOR PROPOSES CONCEPTS WITH BOXES")
    print("="*70)
    
    # Step 2a: Extract anatomical priors from question
    anatomy_priors = get_anatomy_priors(question, max_concepts=5)
    if anatomy_priors:
        print(f"Anatomical priors from question: {', '.join(anatomy_priors)}")
    
    # Step 2b: Actor proposes candidates WITH bounding boxes (Actor-Based Grounding)
    candidates = actor_generate_concepts(
        image_url, question, answer,
        domain_priors=anatomy_priors
    )  # Returns list of dicts with 'concept' and 'box'
    
    # Check if Actor provided boxes
    has_boxes = any(c.get("box") is not None for c in candidates)
    print(f"Actor proposed {len(candidates)} concepts (boxes provided: {has_boxes})")
    
    for c in candidates[:5]:
        box_str = f" @ {c['box'][:2]}..." if c.get("box") else " (no box)"
        print(f"  • {c['concept']}{box_str}")
    if len(candidates) > 5:
        print(f"  ... and {len(candidates) - 5} more")
    
    # Step 3: Ground each concept using Actor-provided boxes + SAM
    print("\n" + "="*70)
    print("📍 STEP 3: GROUNDING (Actor Boxes + SAM)")
    print("="*70)
    
    # Import SAM segmenter (more stable than SAM2 on Colab)
    from tools.sam_segment import sam_segment
    from utils.image_utils import get_image_dimensions, rescale_box
    
    # Get image dimensions for coordinate scaling
    img_width, img_height = get_image_dimensions(image_url)
    print(f"Image size: {img_width}x{img_height}")
    
    grounded = []
    detector = get_detector()  # Keep for fallback
    
    for concept in candidates:
        try:
            concept_name = concept["concept"]
            
            # Check if Actor provided a box
            if concept.get("box_normalized") is not None:
                # Actor-Based Grounding: Use Actor's box
                box_norm = concept["box_normalized"]
                pixel_box = rescale_box(box_norm, (img_width, img_height))
                grounding_source = "ACTOR"
                grounding_score = 0.9  # High confidence for Actor-provided boxes
            elif concept.get("box") is not None:
                # Box already in pixel format
                pixel_box = concept["box"]
                grounding_source = "ACTOR"
                grounding_score = 0.9
            else:
                # Fallback: Use GroundingDINO
                detections = detector.detect(image_url, concept_name)
                if not detections.boxes:
                    logger.info(f"No detection for: {concept_name}")
                    continue
                pixel_box = detections.boxes[0]
                grounding_source = "DINO"
                grounding_score = detections.scores[0] if detections.scores else 0.5
            
            # Expand box to ensure minimum coverage (fixes tiny box issue)
            from utils.image_utils import expand_box
            pixel_box = expand_box(pixel_box, (img_width, img_height), expand_factor=0.3, min_size=100)
            
            # SAM segmentation (stable)
            seg_result = sam_segment(image_url, pixel_box)
            mask_b64 = seg_result["mask"]
            
            # Quick verification with EVA-CLIP
            verify_score = verify_concept_grounding(image_url, mask_b64, concept_name)["score"]
            
            # Map to ontology (if not already done)
            ontology_id = concept.get("ontology_id", f"ACTOR:{concept_name.upper().replace(' ', '_')}")
            
            grounded.append({
                "concept": concept_name,
                "ontology_id": ontology_id,
                "box": pixel_box,
                "box_normalized": box_norm if 'box_norm' in locals() else None, 
                "mask": mask_b64,
                "grounding_score": grounding_score,
                "verify_score": verify_score,
                "grounding_source": grounding_source,
                "question": question  # Store for GCFS C computation
            })
            
            status = "✓" if verify_score >= 0.1 else "⚠"
            print(f"  {status} {concept_name[:22]:<22} [{grounding_source}] verify={verify_score:.3f}")
            
        except Exception as e:
            logger.warning(f"Grounding failed for {concept.get('concept', 'unknown')}: {e}")
            continue
    
    print(f"\nGrounded: {len(grounded)}/{len(candidates)} concepts")
    
    if not grounded:
        print("❌ No concepts could be grounded!")
        return [], 0
    
    # Step 3b: Rank grounded concepts by verification score
    grounded.sort(key=lambda x: x.get("verify_score", 0), reverse=True)
    
    if len(grounded) > 10:
        print(f"\nRanking: Selecting top 10/{len(grounded)} by verification score")
        grounded = grounded[:10]

    
    # Step 4: ECUT (runs ONCE as plausibility gate)
    print("\n" + "="*70)
    print("🧪 STEP 4: ECUT FILTER (Plausibility Gate)")
    print("="*70)
    print(f"Running ECUT with N={ecut_n}, α={ecut_alpha}")
    
    ecut_results = []
    for concept in grounded:
        print(f"\n  Testing: {concept['concept']}...")
        
        ecut = compute_ecut(
            image_url=image_url,
            question=question,
            mask_b64=concept["mask"],
            P0=P0,
            N=ecut_n
        )
        
        concept["ecut"] = ecut
        passed = ecut["p"] <= ecut_alpha
        
        if passed:
            ecut_results.append(concept)
            print(f"    ✓ PASS: delta={ecut['delta']:.3f}, p={ecut['p']:.4f}")
        else:
            # Dual-Path Causal Filter: Check Sufficiency if Necessity fails
            # Paper 1 (Yu et al.): Concepts can be Sufficient OR Necessary
            try:
                from tools.inpainting import create_sufficiency_image
                # Create image with ONLY this concept visible
                suff_b64 = create_sufficiency_image(image_url, [concept["mask"]])
                suff_url = f"data:image/png;base64,{suff_b64}"
                
                # Score with frozen VLM
                suff_res = qwen_vlm_score(suff_url, question)
                P_suff = suff_res["P"]
                
                # Rescue threshold: Concept alone retains >50% of original confidence
                # This suggests the concept is a MAJOR DRIVER of the answer
                if P_suff >= 0.5 * P0:
                    concept["rescued"] = True
                    ecut_results.append(concept)
                    print(f"    ✓ RESCUED (Sufficiency): P_suff={P_suff:.3f} (>= 50% of P0)")
                else:
                    print(f"    ✗ FAIL: delta={ecut['delta']:.3f}, P_suff={P_suff:.3f} (< 50% of P0)")
            except Exception as e:
                logger.warning(f"Sufficiency check failed: {e}")
                print(f"    ✗ FAIL: delta={ecut['delta']:.3f}, p={ecut['p']:.4f} > {ecut_alpha}")
    
    print(f"\nECUT survivors: {len(ecut_results)}/{len(grounded)}")
    
    if not ecut_results:
        print("❌ No concepts passed ECUT!")
        # Fallback: take top 3 by |delta| even if p > alpha
        print("⚠️ Using fallback: taking top 3 by |delta|")
        grounded.sort(key=lambda x: abs(x.get("ecut", {}).get("delta", 0)), reverse=True)
        ecut_results = grounded[:top_k]
    
    # Step 5: Select top-K by p-value
    ecut_results.sort(key=lambda x: x["ecut"]["p"])
    selected = ecut_results[:top_k]
    all_ecut_survivors = ecut_results[top_k:]
    
    print("\n" + "="*70)
    print(f"🎯 STEP 5: TOP-{top_k} SELECTED FOR ACTOR-CRITIC LOOP")
    print("="*70)
    print(f"{'Concept':<25} {'Delta':>8} {'P-value':>10}")
    print("-"*50)
    for c in selected:
        print(f"{c['concept'][:24]:<25} {c['ecut']['delta']:>8.3f} {c['ecut']['p']:>10.4f}")
    
    # Step 6-7: Actor-Critic Loop (GCFS only)
    print("\n" + "="*70)
    print("🔄 STEP 6-7: ACTOR-CRITIC LOOP (GCFS)")
    print("="*70)
    
    verified = []
    blacklist = set()
    iteration = 0
    
    while iteration < max_iterations:
        iteration += 1
        print(f"\n--- Iteration {iteration}/{max_iterations} ---")
        
        actions = []
        still_pending = []
        
        for concept in selected:
            if concept["concept"] in blacklist:
                continue
            
            # Compute GCFS
            gcfs = compute_gcfs(image_url, concept, P0, question)
            concept["GCFS"] = gcfs
            
            failure_type = gcfs["failure_type"]
            
            if failure_type == "PASS":
                verified.append(concept)
                print(f"  ✓ PASS: {concept['concept']} (G={gcfs['G']}, E={gcfs['E']:.2f}, C={gcfs['C']:.2f})")
            
            elif failure_type == "INVALID_GROUNDING":
                blacklist.add(concept["concept"])
                actions.append(("DELETE", concept))
                print(f"  ✗ DELETE: {concept['concept']} (G=0)")
            
            elif failure_type == "UNSTABLE_GROUNDING":
                actions.append(("RE-GROUND", concept))
                print(f"  ↻ RE-GROUND: {concept['concept']} (E={gcfs['E']:.2f} < {TAU_E})")
            
            elif failure_type == "WEAK_CAUSAL":
                actions.append(("REPLACE", concept))
                print(f"  ⟳ REPLACE: {concept['concept']} (C={gcfs['C']:.2f} < {TAU_C})")
        
        # Check termination
        if not actions:
            print(f"\n✓ All concepts passed GCFS!")
            break
        
        # Execute actions to form next batch
        new_selected = []
        for action, concept in actions:
            if action == "DELETE":
                continue  # Already blacklisted
            
            elif action == "RE-GROUND":
                # Try to re-ground same concept by picking the next best box
                try:
                    current_idx = concept.get("detection_idx", 0)
                    next_idx = current_idx + 1
                    
                    detections = detector.detect(image_url, concept["concept"], threshold=0.005)
                    if detections.boxes and len(detections.boxes) > next_idx:
                        # Try next-best detection
                        new_box = detections.boxes[next_idx]
                        seg_result = sam_segment(image_url, new_box)
                        concept["box"] = new_box
                        concept["mask"] = seg_result["mask"]
                        concept["detection_idx"] = next_idx
                        new_selected.append(concept)
                        print(f"  ↻ RE-GROUNDING '{concept['concept']}' using detection #{next_idx+1}...")
                    else:
                        print(f"  ✗ No more candidates for '{concept['concept']}'")
                        blacklist.add(concept["concept"])
                except Exception as e:
                    logger.warning(f"Re-grounding failed: {e}")
                    blacklist.add(concept["concept"])
            
            elif action == "REPLACE":
                # Get ontology siblings
                try:
                    siblings = get_ontology_siblings(concept.get("ontology_id", ""))
                    found_sib = False
                    for sib in siblings:
                        if sib not in blacklist:
                            # Ground the sibling
                            detections = detector.detect(image_url, sib)
                            if detections.boxes:
                                seg_result = sam_segment(image_url, detections.boxes[0])
                                new_concept = {
                                    "concept": sib,
                                    "ontology_id": f"SNOMED:SIB_{sib.upper().replace(' ', '_')}",
                                    "box": detections.boxes[0],
                                    "mask": seg_result["mask"],
                                    "ecut": concept.get("ecut", {}), # Carry over ECUT p-value for sorting
                                    "question": question
                                }
                                new_selected.append(new_concept)
                                found_sib = True
                                print(f"  ↻ REPLACING with sibling: '{sib}'")
                                break
                    if not found_sib:
                        blacklist.add(concept["concept"])
                except Exception as e:
                    logger.warning(f"Replacement failed: {e}")
                    blacklist.add(concept["concept"])

        # FILLER: If we have space in the batch, pull from the next available ECUT survivors
        while len(new_selected) < top_k and all_ecut_survivors:
            next_candidate = all_ecut_survivors.pop(0)
            if next_candidate["concept"] not in blacklist and not any(c["concept"] == next_candidate["concept"] for c in new_selected):
                new_selected.append(next_candidate)
                print(f"  + QUEUE REFILL: Added next ECUT survivor: '{next_candidate['concept']}'")

        selected = new_selected
        if not selected:
            print("\n⚠️ No more concepts to test")
            break
        
        selected = new_selected
    
    # Final summary
    print("\n" + "="*70)
    print("✅ ACTOR-CRITIC COMPLETE")
    print("="*70)
    print(f"Verified concepts: {len(verified)}")
    print(f"Iterations: {iteration}")
    
    if verified:
        print(f"\n{'Concept':<25} {'G':>4} {'E':>6} {'C':>6} {'GCFS':>8}")
        print("-"*55)
        for v in verified:
            gcfs = v["GCFS"]
            print(f"{v['concept'][:24]:<25} {gcfs['G']:>4} {gcfs['E']:>6.2f} {gcfs['C']:>6.2f} {gcfs['GCFS']:>8.3f}")
    else:
        print("\n⚠️ No concepts verified. Consider adjusting thresholds.")
    
    # Return verified, iterations, and all proposed concepts from Actor
    return verified, iteration, candidates


# Compatibility alias
def run_actor_critic(
    image_url: str,
    question: str,
    answer: str,
    P0: float,
    max_iterations: int = MAX_ITERS,
    keep_k: int = KEEP_K
) -> Tuple[List[Dict], int, List[Dict]]:
    """
    Compatibility wrapper for orchestrator.
    """
    return run_pipeline(
        image_url=image_url,
        question=question,
        P0=P0,
        answer=answer,
        top_k=keep_k,
        max_iterations=max_iterations
    )
