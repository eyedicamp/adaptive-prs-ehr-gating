MODEL_DISPLAY_MAP = {
    "LR_EHR_PRS_concat": "LR (EHR + PRS concat)",
    "GATING_2EXPERT": "Two-expert gating",
    "EARLY_FUSION": "Early fusion",
    "RESIDUAL_PRS": "Residual fusion",
    "MLP_CONCAT": "MLP concat",
    "FTTRANSFORMER": "FT-Transformer",
}

SEX_DISPLAY_MAP = {0: "Female", 1: "Male", "0": "Female", "1": "Male", "F": "Female", "M": "Male"}

FEATURE_DISPLAY_MAP = {
    "p21022": "Age",
    "p31_Female": "Sex: Female",
    "p31_Male": "Sex: Male",
    "p20116_i0_Current": "Smoking status: Current",
    "p20116_i0_Prefer not to answer": "Smoking: Prefer not to answer",
    "p30720_i0": "Systolic BP",
    "p30760_i0": "Diastolic BP",
    "p30690_i0": "Pulse rate",
    "p30630_i0": "HbA1c",
    "p30010_i0": "Standing height",
    "p30030_i0": "Sitting height",
    "p48_i0": "Waist circumference",
    "p50_i0": "Hip circumference",
    "p21002_i0": "BMI",
}


def pretty_feature_label(code: str) -> str:
    if code in FEATURE_DISPLAY_MAP:
        return FEATURE_DISPLAY_MAP[code]
    if code.startswith("p") and "_" in code:
        base, *rest = code.split("_")
        base_num = base.lstrip("p")
        inst = None
        for r in rest:
            if r.startswith("i"):
                inst = r.lstrip("i")
        if base_num.isdigit():
            return f"UKB field {base_num}" + (f" (instance {inst})" if inst else "")
    return code
