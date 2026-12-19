def calculate_claim(
    eligible_amount,
    deductible=0,
    copay_percentage=0,
    sublimit=None
):
    """
    Calculate an estimated insurance claim amount.

    Assumption:
    1. Apply the policy sublimit first.
    2. Deduct the deductible.
    3. Apply co-payment to the remaining amount.

    Actual policy rules may use a different calculation order.
    """

    if eligible_amount < 0 or deductible < 0:
        raise ValueError("Amounts cannot be negative.")

    if not 0 <= copay_percentage <= 100:
        raise ValueError("Co-payment must be between 0 and 100.")

    # Apply sublimit
    if sublimit is not None:
        if sublimit < 0:
            raise ValueError("Sublimit cannot be negative.")

        eligible_after_sublimit = min(
            eligible_amount,
            sublimit
        )
    else:
        eligible_after_sublimit = eligible_amount

    # Apply deductible
    amount_after_deductible = max(
        0,
        eligible_after_sublimit - deductible
    )

    # Apply co-payment
    copay_amount = (
        amount_after_deductible * copay_percentage / 100
    )

    estimated_payable = (
        amount_after_deductible - copay_amount
    )

    return {
        "original_eligible_amount": round(eligible_amount, 2),
        "eligible_after_sublimit": round(eligible_after_sublimit, 2),
        "deductible": round(deductible, 2),
        "copay_percentage": copay_percentage,
        "copay_amount": round(copay_amount, 2),
        "estimated_insurer_payable": round(estimated_payable, 2)
    }