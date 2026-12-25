from langflow.custom import Component
from langflow.io import MessageTextInput, Output
from langflow.schema import Message
import re
import os
import joblib
import numpy as np

GRADE_MAP = {
    "a+": 4.00, "a": 4.00, "a-": 3.67,
    "b+": 3.33, "b": 3.00, "b-": 2.67,
    "c+": 2.33, "c": 2.00, "c-": 1.67,
    "d+": 1.33, "d": 1.00, "e": 0.00, "f": 0.00,
}

class AcademicRiskFuzzyEngine(Component):
    display_name = "Academic Risk Fuzzy & ML Engine"
    description = "Combines Fuzzy Logic (PBL 3), ML Model (PBL 4), and Conflict Resolution aligned with UKM F1-F10 / R1-R10."
    icon = "sliders"

    inputs = [
        MessageTextInput(
            name="valid_query",
            display_name="Valid Student Query",
            info="Connect from Guardrail Valid -> To LLM",
        ),
    ]

    outputs = [
        Output(display_name="Fuzzy & ML Evaluation", name="fuzzy_output", method="evaluate_risk"),
    ]

    def _extract_grade(self, text_lower: str):
        num_m = re.search(r'(?:midterm[\s_]*|core\s+course\s+)?grade\b[^a-z0-9]{0,10}(\d+(?:\.\d+)?)', text_lower)
        if num_m:
            return float(num_m.group(1))
        let_m = re.search(r'(?:midterm[\s_]*|core\s+course\s+)?grade\b[^a-z0-9]{0,10}([a-f][+-]?)', text_lower)
        if let_m and let_m.group(1) in GRADE_MAP:
            return GRADE_MAP[let_m.group(1)]
        return None

    def _predict_ml(self, att: float, study: float, grade: float, cgpa: float, min_att: float) -> tuple[str, float, str]:
        model_path = "rf_risk_model.joblib"
        if os.path.exists(model_path):
            clf = joblib.load(model_path)
            probs = clf.predict_proba(np.array([[att, study, grade, cgpa]]))[0]
            idx = int(np.argmax(probs))
            labels = ["LOW RISK", "MEDIUM RISK", "HIGH RISK"]
            return labels[idx], round(float(probs[idx]), 2), "RF-joblib"
        if cgpa < 2.0 or att < min_att or grade < 2.0:
            return "HIGH RISK", 0.88, "Heuristic-Fallback"
        elif cgpa > 3.0 and att > 90 and grade >= 2.0:
            return "LOW RISK", 0.91, "Heuristic-Fallback"
        return "MEDIUM RISK", 0.72, "Heuristic-Fallback"

    def evaluate_risk(self) -> Message:
        text = self.valid_query.text if hasattr(self.valid_query, "text") else str(self.valid_query)
        text_lower = text.lower()

        is_odl = "odl" in text_lower
        min_att = 80.0 if is_odl else 70.0
        mode_label = "ODL" if is_odl else "Conventional"

        att_m = re.search(r'attendance\b[^0-9]{0,20}(\d+(?:\.\d+)?)', text_lower)
        stu_m = re.search(r'study(?:[\s_]*(?:hours?|time))?\b[^0-9]{0,15}(\d+(?:\.\d+)?)', text_lower)
        gpa_m = re.search(r'c?gpa\b[^0-9]{0,15}(\d+(?:\.\d+)?)', text_lower)

        att = float(att_m.group(1)) if att_m else None
        study = float(stu_m.group(1)) if stu_m else None
        grade = self._extract_grade(text_lower)
        cgpa = float(gpa_m.group(1)) if gpa_m else None

        if cgpa is None and att is None:
            return Message(
                text="POLICY_QUERY_ONLY (No CGPA or attendance metrics provided; answer strictly from Retrieved Policy Context and conversation memory.)"
            )

        # 1. Fuzzy Membership Calculation (PBL 3) - normalize weights for provided inputs
        terms = []
        if att is not None:
            mu_att = max(0.0, min(1.0, (95.0 - att) / 15.0))
            terms.append((0.30, mu_att))
        if study is not None:
            mu_stu = max(0.0, min(1.0, (14.0 - study) / 10.0))
            terms.append((0.20, mu_stu))
        if grade is not None:
            mu_grd = max(0.0, min(1.0, (3.5 - grade) / 1.7))
            terms.append((0.25, mu_grd))
        if cgpa is not None:
            mu_gpa = max(0.0, min(1.0, (3.5 - cgpa) / 1.5))
            terms.append((0.25, mu_gpa))

        total_w = sum(w for w, _ in terms)
        fuzzy_score = round((sum(w * mu for w, mu in terms) / total_w) * 100, 2)
        if fuzzy_score >= 65:
            fuzzy_label = "HIGH RISK"
        elif fuzzy_score >= 35:
            fuzzy_label = "MEDIUM RISK"
        else:
            fuzzy_label = "LOW RISK"

        # 2. ML Prediction (PBL 4) - neutral defaults only when optional metrics omitted
        ml_att = att if att is not None else 85.0
        ml_study = study if study is not None else 10.0
        ml_grade = grade if grade is not None else (cgpa if cgpa is not None else 3.0)
        ml_cgpa = cgpa if cgpa is not None else 3.0
        ml_label, ml_conf, ml_src = self._predict_ml(ml_att, ml_study, ml_grade, ml_cgpa, min_att)

        # 3. Symbolic Rule Status (PBL 2 - aligned with F1-F10 / R1-R10)
        probation_flag = "N/A"
        exam_eligible = "N/A"
        if cgpa is not None:
            if cgpa < 1.0:
                probation_flag = "DISMISSAL RISK (R3/F3: CGPA < 1.00)"
            elif cgpa < 2.0:
                probation_flag = "YES - Conditional Pass / Probation (R2/F2: CGPA 1.00-1.99)"
            else:
                probation_flag = "NO (CGPA >= 2.00)"
        if att is not None:
            exam_eligible = (
                f"YES ({mode_label} Attendance {att}% >= {int(min_att)}%)"
                if att >= min_att
                else f"NO - Barred (R1/F1: {mode_label} Attendance {att}% < {int(min_att)}%)"
            )

        rule_override = None
        if cgpa is not None and cgpa < 1.0:
            rule_status = "RED / HIGH RISK (R3/F3: Academic Dismissal threshold CGPA < 1.00)"
            rule_override = "HIGH RISK"
        elif cgpa is not None and cgpa < 2.0:
            rule_status = "RED / HIGH RISK (R2/F2: Conditional Pass / Probation 1.00-1.99)"
            rule_override = "HIGH RISK"
        elif att is not None and att < min_att:
            rule_status = f"RED / HIGH RISK (R1/R4/F10: Worst-Case Red Override - {mode_label} Attendance < {int(min_att)}%)"
            rule_override = "HIGH RISK"
        elif grade is not None and grade < 2.0:
            rule_status = "RETAKE REQUIRED (R7/F5/F6: Core course grade <= C- must be retaken)"
        elif cgpa is not None and att is not None and cgpa > 3.0 and min_att <= att <= 90.0:
            rule_status = "YELLOW / MEDIUM RISK (R6/F8/F10: Worst-Case Yellow Override)"
        elif cgpa is not None and 2.0 <= cgpa <= 3.0:
            rule_status = "YELLOW / MEDIUM RISK (R5/F8: CGPA 2.00-3.00)"
        elif cgpa is not None and att is not None and cgpa > 3.0 and att > 90.0:
            rule_status = "GREEN / LOW RISK (R9/F9: Healthy Academic State)"
        else:
            rule_status = "PASS (No hard symbolic rule violation)"

        # 4. Conflict Resolution Strategy: Priority Order (Rule > Fuzzy > ML)
        if rule_override:
            final_decision = rule_override
            resolution = "Rule Priority Override (Hard UKM rule R1/R2/R3/R4 supersedes Fuzzy/ML per F10)."
        elif fuzzy_label != ml_label:
            final_decision = fuzzy_label
            resolution = f"Conflict Detected (Fuzzy={fuzzy_label} vs ML={ml_label} [conf={ml_conf}, src={ml_src}]). Resolved via Safety-First Fuzzy Priority."
        else:
            final_decision = fuzzy_label
            resolution = f"Consensus Agreement (Fuzzy & ML [{ml_src}] both predict {final_decision})."

        sys_conf = round(0.6 * (fuzzy_score / 100.0 if final_decision != "LOW RISK" else 1 - fuzzy_score / 100.0) + 0.4 * ml_conf, 2)

        profile_parts = [
            f"Attendance={att}% ({mode_label})" if att is not None else "Attendance=N/A",
            f"Study={study}h/wk" if study is not None else "Study=N/A",
            f"Grade={grade}" if grade is not None else "Grade=N/A",
            f"CGPA={cgpa}" if cgpa is not None else "CGPA=N/A",
        ]

        report = (
            f"Student Profile: {', '.join(profile_parts)}\n"
            f"Symbolic Rule Check: {rule_status} | Probation: {probation_flag} | Exam Eligible: {exam_eligible}\n"
            f"Fuzzy Assessment: {fuzzy_score}/100 ({fuzzy_label}) | ML Model [{ml_src}]: {ml_label} (conf={ml_conf})\n"
            f"Final Decision: {final_decision} (System Confidence={sys_conf}) | Conflict Resolution: {resolution}"
        )
        return Message(text=report)