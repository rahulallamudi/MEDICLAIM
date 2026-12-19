
from app.document_reader import get_full_text

policy = get_full_text("documents/policy.pdf")
bill = get_full_text("documents/hospital_bill.pdf")

print("\n========== INSURANCE POLICY ==========")
print(policy[:2000])

print("\n========== HOSPITAL BILL ==========")
print(bill[:2000])
