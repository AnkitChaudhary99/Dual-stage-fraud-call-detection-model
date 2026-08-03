def fuse_scores(spoofing_score, intent_score, spoofing_weight=0.5, intent_weight=0.5):
    """
    Fuses the spoofing score (from audio) and intent score (from NLP) 
    to calculate a final fraud probability score.
    
    Args:
        spoofing_score (float): Probability of the audio being spoofed/AI-generated (0 to 1).
        intent_score (float): Probability of the conversation intent being fraudulent (0 to 1).
        spoofing_weight (float): Weight applied to the spoofing score.
        intent_weight (float): Weight applied to the intent score.
        
    Returns:
        float: Final fused risk score.
        str: Final classification label.
    """
    
    # Normalize weights just in case
    total_weight = spoofing_weight + intent_weight
    w1 = spoofing_weight / total_weight
    w2 = intent_weight / total_weight
    
    # Simple weighted average for fusion
    final_score = (w1 * spoofing_score) + (w2 * intent_score)
    
    # Thresholding for final verdict
    if final_score > 0.65:
        verdict = "Fraudulent Call Detected (High Risk)"
    elif final_score > 0.4:
        verdict = "Suspicious Call (Medium Risk)"
    else:
        verdict = "Genuine Call (Low Risk)"
        
    return final_score, verdict

if __name__ == "__main__":
    # Quick test
    s_score = 0.8
    i_score = 0.9
    f_score, v = fuse_scores(s_score, i_score)
    print(f"Test -> Score: {f_score:.2f}, Verdict: {v}")
