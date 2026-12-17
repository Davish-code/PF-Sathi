from typing import Dict

WAGE_CEILING_2026 = 25000
WAGE_CEILING_OLD = 15000


def _round_half_up(val: float) -> int:
    return int(val + 0.5)


def compute_epf_2026(
    basic_plus_da: int,
    cap_at_ceiling: bool = True,
    is_eps_member: bool = True,
) -> Dict[str, int | str | bool]:
    """
    Deterministic 2026 EPF/EPS/EDLI monthly contribution calculator
    under EPFO Notification S.O. 5109(E) (effective 17 September 2026).
    Zero AI models.
    """
    wage = max(0, int(basic_plus_da))
    pf_base = min(wage, WAGE_CEILING_2026) if cap_at_ceiling else wage
    eps_base = min(wage, WAGE_CEILING_2026)

    emp_epf = _round_half_up(pf_base * 0.12)
    er_total_12 = _round_half_up(pf_base * 0.12)
    er_eps = _round_half_up(eps_base * 0.0833) if is_eps_member else 0
    er_epf = max(0, er_total_12 - er_eps)

    edli_base = min(wage, WAGE_CEILING_2026)
    er_edli = _round_half_up(edli_base * 0.005)
    er_admin = _round_half_up(edli_base * 0.005)

    old_base = min(wage, WAGE_CEILING_OLD) if cap_at_ceiling else wage
    old_emp_epf = _round_half_up(old_base * 0.12)

    mandatory = wage <= WAGE_CEILING_2026
    return {
        "basic_plus_da": wage,
        "pf_base": pf_base,
        "employee_epf": emp_epf,
        "employer_eps": er_eps,
        "employer_epf": er_epf,
        "employer_edli": er_edli,
        "employer_admin": er_admin,
        "total_credited_monthly": emp_epf + er_eps + er_epf,
        "employer_total_outflow": er_total_12 + er_edli + er_admin,
        "old_employee_epf": old_emp_epf,
        "employee_delta_vs_old": emp_epf - old_emp_epf,
        "mandatory_coverage": mandatory,
        "coverage_note": (
            "Mandatory EPF + EPS coverage (Basic+DA <= ₹25,000 under S.O. 5109(E))."
            if mandatory
            else "Above ₹25,000 statutory ceiling (voluntary for new joiners; existing members continue)."
        ),
    }


def should_show_calculator(faq_id: str, question: str) -> bool:
    """Trigger calculator deterministically on wage-ceiling or PF contribution FAQs."""
    fid = (faq_id or "").lower()
    q = (question or "").lower()
    if fid in ("member_039", "epfo_005", "epfo_006", "member_001", "member_002"):
        return True
    keywords = ("wage ceiling", "salary limit", "25,000", "25000", "12%", "8.33%", "contribution rate")
    return any(k in q for k in keywords)