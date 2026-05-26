import csv
import os
import re


INPUT_CSV = "data/structured/vendor_financial_risk_data_enriched.csv"
OUTPUT_DIR = "data/wiki_financial"


def slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def normalize_flag(value: str) -> str:
    value = str(value).strip()
    if value.lower() in {"yes", "true", "1"}:
        return "Yes"
    if value.lower() in {"no", "false", "0"}:
        return "No"
    return value if value else "Unknown"


def build_risk_summary(row: dict) -> str:
    vendor_name = row.get("Vendor_Name", "").strip()
    overall_risk = row.get("Overall_Risk_Label", "").strip()

    signals = []

    if normalize_flag(row.get("Late_Payment_Flag", "")) == "Yes":
        signals.append("late payment history")
    if normalize_flag(row.get("Contract_Risk_Flag", "")) == "Yes":
        signals.append("contract-related risk")
    if normalize_flag(row.get("Compliance_Risk_Flag", "")) == "Yes":
        signals.append("compliance-related risk")
    if normalize_flag(row.get("Audit_Rights_Flag", "")) == "Yes":
        signals.append("audit rights obligations")
    if normalize_flag(row.get("Data_Privacy_Flag", "")) == "Yes":
        signals.append("data privacy obligations")
    if normalize_flag(row.get("Anti_Corruption_Flag", "")) == "Yes":
        signals.append("anti-corruption obligations")
    if normalize_flag(row.get("Background_Check_Flag", "")) == "Yes":
        signals.append("background check requirements")
    if normalize_flag(row.get("Regulatory_Compliance_Flag", "")) == "Yes":
        signals.append("regulatory compliance requirements")

    if signals:
        signal_text = ", ".join(signals)
        return (
            f"{vendor_name} is associated with {signal_text}. "
            f"The overall recorded risk label is {overall_risk}."
        )

    return (
        f"{vendor_name} does not show major flagged payment, contract, compliance, "
        f"or governance risk signals in the structured dataset. "
        f"The overall recorded risk label is {overall_risk}."
    )


def build_vendor_wiki_text(row: dict) -> str:
    vendor_id = row.get("Vendor_ID", "").strip()
    vendor_name = row.get("Vendor_Name", "").strip()
    country = row.get("Country", "").strip()
    annual_spend = row.get("Annual_Spend_USD", "").strip()
    late_payments = normalize_flag(row.get("Late_Payment_Flag", ""))
    contract_risk = normalize_flag(row.get("Contract_Risk_Flag", ""))
    compliance_risk = normalize_flag(row.get("Compliance_Risk_Flag", ""))
    overall_risk = row.get("Overall_Risk_Label", "").strip()
    contract_id = row.get("Related_Contract_ID", "").strip()

    contract_type = row.get("Contract_Type", "").strip()
    vendor_category = row.get("Vendor_Category", "").strip()
    termination_strength = row.get("Termination_Clause_Strength", "").strip()
    payment_term_days = row.get("Payment_Term_Days", "").strip()
    late_payment_interest = normalize_flag(row.get("Late_Payment_Interest_Flag", ""))
    indemnity = normalize_flag(row.get("Indemnity_Flag", ""))
    audit_rights = normalize_flag(row.get("Audit_Rights_Flag", ""))
    data_privacy = normalize_flag(row.get("Data_Privacy_Flag", ""))
    security_breach = normalize_flag(row.get("Security_Breach_Notification_Flag", ""))
    anti_corruption = normalize_flag(row.get("Anti_Corruption_Flag", ""))
    subcontracting = normalize_flag(row.get("Subcontracting_Restriction_Flag", ""))
    insurance = normalize_flag(row.get("Insurance_Requirement_Flag", ""))
    background_check = normalize_flag(row.get("Background_Check_Flag", ""))
    regulatory_compliance = normalize_flag(row.get("Regulatory_Compliance_Flag", ""))
    notes_from_contract = row.get("Notes_From_Contract", "").strip()

    risk_summary = build_risk_summary(row)

    wiki_text = f"""Vendor Risk Wiki Page
=====================

Vendor Name: {vendor_name}
Vendor ID: {vendor_id}

Overview
--------
{vendor_name} is a vendor record associated with contract {contract_id} in {country}.
It is categorized as a {vendor_category} vendor under a {contract_type}.

Structured Financial / Risk Profile
-----------------------------------
- Country: {country}
- Annual Spend USD: {annual_spend}
- Late Payments: {late_payments}
- Contract Risk Flag: {contract_risk}
- Compliance Risk Flag: {compliance_risk}
- Overall Risk Label: {overall_risk}
- Related Contract ID: {contract_id}

Contract and Governance Signals
-------------------------------
- Contract Type: {contract_type}
- Vendor Category: {vendor_category}
- Termination Clause Strength: {termination_strength}
- Payment Term Days: {payment_term_days}
- Late Payment Interest Flag: {late_payment_interest}
- Indemnity Flag: {indemnity}
- Audit Rights Flag: {audit_rights}
- Data Privacy Flag: {data_privacy}
- Security Breach Notification Flag: {security_breach}
- Anti-Corruption Flag: {anti_corruption}
- Subcontracting Restriction Flag: {subcontracting}
- Insurance Requirement Flag: {insurance}
- Background Check Flag: {background_check}
- Regulatory Compliance Flag: {regulatory_compliance}

Risk Summary
------------
{risk_summary}

Contract Notes
--------------
{notes_from_contract}

Possible Interpretation
-----------------------
This vendor should be reviewed together with related contract terms, policy requirements,
and any additional enterprise evidence before making a final vendor risk decision.
"""
    return wiki_text


def build_financial_wiki(input_csv=INPUT_CSV, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)

    created_files = []

    with open(input_csv, "r", encoding="utf-8-sig") as infile:
        reader = csv.DictReader(infile)

        print("Detected CSV columns:", reader.fieldnames)

        for row_num, row in enumerate(reader, start=1):
            vendor_name = row.get("Vendor_Name", "").strip()

            if not vendor_name:
                vendor_name = f"vendor_{row_num}"

            filename = f"{slugify(vendor_name)}.txt"
            output_path = os.path.join(output_dir, filename)

            wiki_text = build_vendor_wiki_text(row)

            with open(output_path, "w", encoding="utf-8") as outfile:
                outfile.write(wiki_text)

            created_files.append(output_path)

    print(f"\nCreated {len(created_files)} wiki files in: {output_dir}")
    for path in created_files:
        print(path)


if __name__ == "__main__":
    build_financial_wiki()