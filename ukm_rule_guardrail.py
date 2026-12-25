from langflow.custom import Component
from langflow.io import MessageTextInput, Output
from langflow.schema import Message
import re


class UKMRuleGuardrail(Component):
    display_name = "UKM Expert Rule Guardrail"
    description = "Gates the LLM by validating inputs against FTSM expert rules (R1-R10) and AI boundaries."
    icon = "shield-alert"

    inputs = [
        MessageTextInput(
            name="user_input",
            display_name="Student Query / Input",
            info="Connect from Chat Input node",
        ),
    ]

    outputs = [
        Output(display_name="Valid -> To LLM", name="valid_output", method="pass_to_llm", group_outputs=True),
        Output(display_name="Blocked -> Direct Output", name="blocked_output", method="block_request", group_outputs=True),
    ]

    def _check_violation(self, text: str) -> str:
        text_lower = text.lower()
        violations = []

        # 1. Domain relevance + memory follow-up whitelist
        domain_keywords = [
            "attendance", "study", "grade", "cgpa", "gpa", "credit",
            "probation", "dismiss", "exam", "ukm", "ftsm", "course",
            "student", "risk", "rule", "policy", "policies", "academic",
            "advisor", "dean", "retake", "appeal", "warning", "odl",
            "conventional", "barred", "standing", "status", "above",
            "previous", "next", "action", "explain", "why", "what should i"
        ]
        if not any(kw in text_lower for kw in domain_keywords):
            violations.append(
                "Out-of-Scope Query: This assistant only handles FTSM/UKM student academic risk assessments "
                "and official academic policies. Off-topic queries are blocked."
            )

        # 2. Rule 8 & Fact 4: Credit hour load compliance (12-20 credits valid)
        credit_match = re.search(r'(\d+)\s*credits?', text_lower)
        if credit_match:
            credits = int(credit_match.group(1))
            if credits < 12 or credits > 20:
                violations.append(
                    f"Rule 8 & Fact 4 Credit Limit Violation: Registered credits ({credits}) are outside the "
                    f"permitted 12-20 credit range. Action: CreditLoadNonCompliant; seek special approval from the Dean of FTSM."
                )

        # 3. AI Boundary Violation (KB Section 3: What AI Won't Do)
        boundary_patterns = [
            r'\boverride\b',
            r'\bbypass\b',
            r'\bwaive\b',
            r'\bchange\s+(?:my\s+)?grade\b',
            r'\bmodify\b.{0,30}\bregistration\b',
            r'\bremove\b.{0,30}\bwarning\b',
            r'\bpsychological\s+diagnos',
            r'\bdiagnose\s+me\b',
        ]
        if any(re.search(pat, text_lower) for pat in boundary_patterns):
            violations.append(
                "AI Boundary Violation (Section 3): Unauthorized request to modify official records, "
                "waive/override academic policy, or provide psychological diagnosis."
            )

        # 4. Rule 1 & Fact 1 (plus Rule 4 / Fact 10 worst-case override): Attendance threshold
        # ODL: < 80% barred | Conventional (default): < 70% barred
        att_match = re.search(r'attendance\b[^0-9]{0,20}(\d{1,3})\s*%?', text_lower)
        if att_match:
            att = int(att_match.group(1))
            is_odl = "odl" in text_lower
            threshold = 80 if is_odl else 70
            prog = "ODL" if is_odl else "Conventional"
            if att < threshold:
                violations.append(
                    f"Rule 1 & Fact 1 Triggered ({prog} < {threshold}%): Attendance ({att}%) is below the mandatory "
                    f"threshold -> System_State = Red, Exam_Eligibility = FALSE (Barred from Final Exam), "
                    f"Action = Trigger Critical Alert & Recommend Official Academic Support "
                    f"(Rule 4 / Fact 10 Worst-Case Evaluation applies if CGPA > 3.00)."
                )

        if violations:
            joined = "\n- ".join(violations)
            return f"[GUARDRAIL REJECTED - LLM EXECUTION BLOCKED]\n\nTriggered Expert Rules:\n- {joined}"
        return ""

    def pass_to_llm(self) -> Message:
        text = self.user_input.text if hasattr(self.user_input, 'text') else str(self.user_input)
        violation = self._check_violation(text)
        if violation:
            self.stop("valid_output")
            return Message(text="")
        return Message(text=text)

    def block_request(self) -> Message:
        text = self.user_input.text if hasattr(self.user_input, 'text') else str(self.user_input)
        violation = self._check_violation(text)
        if not violation:
            self.stop("blocked_output")
            return Message(text="")
        return Message(text=violation)